"""План экспериментов Whisper. Каждый запуск получает свой каталог и процесс Kedro."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.common.hashing import sha256_of_file
from src.common.io import read_json
from src.common.paths import atomic_write
from src.config.schemas import EncoderPretrainConfig, TextConfig, TrainingConfig
from src.evaluation import metrics
from src.evaluation.error_analysis import rescored_zero_shot
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS
from src.training.datasets import SpeechDataset

RUNS = Path("runs/train")
HOLDOUTS = "data/unlabeled/holdouts"
METRICS = (
    "wer", "cer", "cer_foreign", "cs_recall", "pier", "script_confusion",
    "n_utts", "n_foreign_ref", "n_foreign_spans", "n_foreign_chars",
)


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    mode: Literal["pretrain_encoder", "zero_shot", "standard", "blended"]
    encoder: str | None = None

    @property
    def output(self) -> Path:
        return RUNS / self.name

    @property
    def pipeline(self) -> str:
        return "training" if self.mode in ("standard", "blended") else self.mode


class ASRCache(BaseModel):
    """Один набор данных для всех сравнений плана. Benchmark при подборе не читаем."""
    model_config = ConfigDict(extra="forbid")
    data_dir: str = Field(min_length=1, pattern=r"^[^,\r\n]+$")
    train_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    val_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def check(self, split: str, info: dict) -> None:
        digest = {"train": self.train_sha256, "val": self.val_sha256}[split]
        if info["sha256"] != digest:
            raise ValueError(f"{split}: SHA-256 не совпадает с планом")


class TrainingBatch(BaseModel):
    """Общие параметры батча для сопоставимых запусков LoRA и Blended LoRA."""
    model_config = ConfigDict(extra="forbid")
    batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    gradient_checkpointing: bool


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, pattern=r"^[^,\r\n]+$")
    revision: str = Field(min_length=1, pattern=r"^[^,\r\n]+$")
    seed: int = Field(ge=0, lt=2**32)
    cache: ASRCache | None = None
    training_batch: TrainingBatch | None = None
    experiments: list[Experiment] = Field(min_length=1)

    @model_validator(mode="after")
    def check_order(self):
        names, ids, encoders = set(), set(), set()
        for exp in self.experiments:
            if exp.name.casefold() in names or exp.id in ids:
                raise ValueError(f"Повтор имени или ID: {exp.id} / {exp.name}")
            if exp.encoder is not None and (exp.encoder not in encoders or exp.mode == "pretrain_encoder"):
                raise ValueError(f"{exp.id}: encoder должен указывать на предшествующий pretrain_encoder")
            if exp.mode == "pretrain_encoder":
                encoders.add(exp.id)
            ids.add(exp.id)
            names.add(exp.name.casefold())
        return self

    def select(self, ids: list[str] | None = None) -> list[Experiment]:
        if ids is None:
            return self.experiments
        unknown = set(ids) - {exp.id for exp in self.experiments}
        if unknown:
            raise ValueError(f"Неизвестные эксперименты: {sorted(unknown)}")
        return [exp for exp in self.experiments if exp.id in ids]

    def overrides(self, exp: Experiment) -> list[str]:
        source = self.model
        if exp.encoder:
            parent = self.select([exp.encoder])[0]
            source = (parent.output / "best").as_posix()
        params = {
            "paths.output_dir": exp.output.as_posix(),
            "model.model_name_or_path": source,
            "model.revision": self.revision,
            "model.lora.enabled": exp.pipeline == "training",
            "model.lora.mode": "blended" if exp.mode == "blended" else "standard",
            "training.evaluate_benchmark": False,
            "training.trainer.seed": self.seed,
        }
        if self.cache and exp.mode != "pretrain_encoder":
            params["paths.data_dir"] = Path(self.cache.data_dir).as_posix()
        if self.training_batch and exp.pipeline == "training":
            for key, value in self.training_batch.model_dump().items():
                params[f"training.trainer.{key}"] = value
        if exp.mode == "pretrain_encoder":
            params.update({"data.frozen_dir": HOLDOUTS, "pretrain_encoder.seed": self.seed})
        return [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in params.items()]


def parameters(plan: Plan, exp: Experiment) -> dict:
    overrides = OmegaConf.to_container(OmegaConf.from_dotlist(plan.overrides(exp)))
    return CONFIG_LOADER_CLASS(conf_source="conf", runtime_params=overrides, **CONFIG_LOADER_ARGS)["parameters"]


def check_inputs(plan: Plan, exp: Experiment) -> None:
    """Проверить входы до загрузки весов. Benchmark здесь не читается."""
    params = parameters(plan, exp)
    if exp.encoder:
        parent = plan.select([exp.encoder])[0]
        if completed(plan, parent) is None:
            raise ValueError(f"{exp.id}: сначала выполните {parent.id}")
    if exp.mode == "pretrain_encoder":
        cfg = EncoderPretrainConfig(**params["pretrain_encoder"])
        for path in (Path(cfg.manifest), Path(HOLDOUTS) / "val.jsonl", Path(HOLDOUTS) / "benchmark.jsonl"):
            if not path.is_file():
                raise FileNotFoundError(path)
        device = cfg.device
    else:
        cfg = TrainingConfig(model=params["model"], paths=params["paths"], **params["training"])
        device = cfg.device
        for split in (["val", "train"] if exp.pipeline == "training" else ["val"]):
            dataset = SpeechDataset(Path(cfg.paths.data_dir), split, TextConfig(**params["text"]))
            if plan.cache:
                plan.cache.check(split, dataset.info)
            print(f"{exp.id} {split}: {len(dataset)} записей, SHA-256 {dataset.info['sha256']}")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна")


def val_scores(report: dict) -> dict:
    if report["mode"] == "zero_shot":
        return report["val"]
    return report["epochs"][report["best_epoch"] - 1]["val"]


def completed(plan: Plan, exp: Experiment) -> dict | None:
    """Возвращать результат только при совпадении параметров и состава выборки."""
    if not exp.output.exists():
        return None
    pretrain = exp.mode == "pretrain_encoder"
    path = exp.output / ("pretrain.json" if pretrain else "run.json")
    if not path.is_file():
        raise ValueError(f"{exp.id}: незавершённый запуск в {exp.output}, задайте новое name")
    report = read_json(path)
    params = parameters(plan, exp)
    best = exp.output / "best"
    if pretrain:
        cfg = EncoderPretrainConfig(**params["pretrain_encoder"])
        valid = (
            report["mode"] == exp.mode and report["model"] == plan.model and report["revision"] == plan.revision
            and report["config"] == cfg.model_dump()
            and len(report["epochs"]) == cfg.epochs and 1 <= report["best_epoch"] <= cfg.epochs
            and report["best_val_l1"] == min(row["val_l1"] for row in report["epochs"])
            and report["epochs"][report["best_epoch"] - 1]["val_l1"] == report["best_val_l1"]
            and str(report["holdout_manifests"]).replace("\\", "/") == HOLDOUTS
            and (best / "config.json").is_file() and any(best.glob("model*.safetensors"))
        )
        if Path(cfg.manifest).is_file():
            valid = valid and report["manifest_sha256"] == sha256_of_file(Path(cfg.manifest))
    else:
        cfg = TrainingConfig(model=params["model"], paths=params["paths"], **params["training"])
        info = read_json(Path(cfg.paths.data_dir) / "info.json")
        if plan.cache:
            plan.cache.check("val", info["val"])
            if exp.pipeline == "training":
                plan.cache.check("train", info["train"])
        metrics_hash = sha256_of_file(Path(metrics.__file__))
        if report["mode"] == exp.mode == "zero_shot" and report["metrics_sha256"] != metrics_hash:
            report = rescored_zero_shot(exp.output, report)
        valid = (
            report["config"] == cfg.model_dump() and report["text"] == TextConfig(**params["text"]).model_dump()
            and report["val_data"] == info["val"] and report["val_limit"] is None
            and bool(report.get("val_reference_sha256"))
            and report["metrics_sha256"] == metrics_hash
        )
        if exp.pipeline == "training":
            weights = "blended_model.pt" if exp.mode == "blended" else "adapter_model.safetensors"
            valid = valid and report["mode"] == "sft" and report["train_data"] == info["train"] and (
                len(report["epochs"]) == cfg.trainer.epochs and (best / weights).is_file()
                and 1 <= report["best_epoch"] <= cfg.trainer.epochs
                and report["best_wer"] == val_scores(report)["overall"]["wer"]
            )
        else:
            valid = valid and report["mode"] == "zero_shot" and (exp.output / "val.jsonl").is_file()
        valid = valid and val_scores(report)["overall"]["n_utts"] == info["val"]["n"]
        if exp.encoder:
            valid = valid and completed(plan, plan.select([exp.encoder])[0]) is not None
    if not valid:
        raise ValueError(f"{exp.id}: параметры, данные или артефакты не совпадают, проверьте {path}")
    return report


def launch(plan: Plan, exp: Experiment) -> None:
    env = dict(os.environ, RUN_NAME=exp.name)
    for key in ("RUN_ID", "MLFLOW_RUN_ID"):
        env.pop(key, None)
    # Отдельный процесс освобождает память CUDA и закрывает MLflow между запусками.
    command = [sys.executable, "-X", "utf8", "-m", "kedro", "run", f"--pipeline={exp.pipeline}"]
    subprocess.run([*command, "--params=" + ",".join(plan.overrides(exp))], env=env, check=True)


def comparison(plan: Plan, path: Path) -> None:
    fields = ["id", "name", "mode", "encoder", "data_dir", "status", "source", "best_epoch", "val_l1",
              *METRICS, "train_sha256", "val_sha256", "val_reference_sha256"]
    with atomic_write(path, mode="w", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for exp in plan.experiments:
            row = exp.model_dump()
            if plan.cache and exp.mode != "pretrain_encoder":
                row["data_dir"] = plan.cache.data_dir
            try:
                report = completed(plan, exp)
            except (OSError, ValueError, KeyError) as exc:
                print(f"{exp.id} INVALID: {exc}", file=sys.stderr)
                writer.writerow(dict(row, status="invalid"))
                continue
            if report is None:
                writer.writerow(dict(row, status="pending"))
                continue
            row.update(status="complete", best_epoch=report.get("best_epoch"))
            if exp.mode == "pretrain_encoder":
                writer.writerow(dict(row, val_l1=report["best_val_l1"]))
                continue
            scores = val_scores(report)
            row.update(
                data_dir=report["config"]["paths"]["data_dir"],
                train_sha256=report.get("train_data", {}).get("sha256"),
                val_sha256=report["val_data"]["sha256"],
                val_reference_sha256=report["val_reference_sha256"],
            )
            for source, values in [("overall", scores["overall"]), *scores["by_source"].items()]:
                writer.writerow(dict(row, source=source, **{k: values.get(k) for k in METRICS}))
