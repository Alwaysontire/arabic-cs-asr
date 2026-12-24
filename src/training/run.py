"""Запуск SFT с выбором лучшей эпохи по WER и оценка исходных весов."""

import logging
import math
from pathlib import Path

import peft
import torch
import transformers
from torch.utils.data import DataLoader, Subset

from src.common.hashing import sha256_of_file
from src.common.io import write_json
from src.config.schemas import TextConfig, TrainingConfig
from src.evaluation import metrics
from src.evaluation.benchmark import evaluate_best
from src.evaluation.validation import reference_hash, score_predictions
from src.prediction.infer import predict, save_predictions
from src.training.blended import LANGUAGES
from src.training.datasets import SpeechDataset
from src.training.model import build_model
from src.training.trainer import build_optimizer, train_epoch

logger = logging.getLogger(__name__)


def check_output(cfg: TrainingConfig) -> Path:
    output = Path(cfg.paths.output_dir)
    if output.exists():
        raise FileExistsError(f"Папка запуска уже существует: {output}. Выберите другое имя.")
    return output


def run_metadata(cfg, text, asr, val_info, mode, limit=None):
    return {
        "mode": mode,
        "config": cfg.model_dump(),
        "text": text.model_dump(),
        "revision": asr.revision,
        "architecture": type(asr.backbone).__name__,
        "decode": asr.decode,
        "val_data": val_info,
        "val_limit": limit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "metrics_sha256": sha256_of_file(Path(metrics.__file__)),
    }


def validate_epoch(asr, val, cfg, text, report, loss, **stats):
    epoch = len(report["epochs"]) + 1
    output = Path(cfg.paths.output_dir)
    predictions = predict(asr, val, cfg.trainer.eval_batch_size)
    save_predictions(predictions, text, output / f"val-{epoch}.jsonl")
    scores = score_predictions(predictions, text)
    logger.info("Эпоха %d, loss %.5f, val %s", epoch, loss, scores["overall"])
    report["epochs"].append(dict(epoch=epoch, train_loss=loss, val=scores, **stats))
    report["val_reference_sha256"] = reference_hash(predictions)
    wer = scores["overall"]["wer"]
    if wer < report.get("best_wer", math.inf):
        asr.save(output / "best")
        report.update(best_epoch=epoch, best_wer=wer)


def select_train(asr, train):
    excluded = asr.excluded_indices(train)
    rows = train.table.select(["utt_id", "duration"]).take(excluded).to_pylist() if excluded else []
    hours = sum(row["duration"] for row in rows) / 3600
    selection = dict(
        n=len(train) - len(rows), hours=train.info["hours"] - hours, excluded_hours=hours, unalignable=rows
    )
    if not excluded:
        return train, selection
    if len(excluded) == len(train):
        raise ValueError("Для CTC не осталось подходящих реплик train")
    logger.warning("Из train исключены %d реплик без выравнивания CTC (%.6f ч)", len(rows), hours)
    skip = set(excluded)
    return Subset(train, [i for i in range(len(train)) if i not in skip]), selection


def fit(cfg: TrainingConfig, text: TextConfig, info: dict) -> dict:
    # Проверяем переносимый кэш до обучения. В цикл обучения benchmark не передаётся.
    benchmark = None
    if cfg.evaluate_benchmark:
        benchmark = SpeechDataset(Path(cfg.paths.data_dir), "benchmark", text, info)
    report = _fit(cfg, text, info)
    if benchmark is not None:
        report["benchmark"] = evaluate_best(cfg, text, benchmark, report)
    return report


def _fit(cfg: TrainingConfig, text: TextConfig, info: dict) -> dict:
    output = check_output(cfg)
    trainer = cfg.trainer
    root = Path(cfg.paths.data_dir)
    train = SpeechDataset(root, "train", text, info)
    val = SpeechDataset(root, "val", text, info)
    asr = build_model(cfg, train=train)
    selected, selection = select_train(asr, train)
    output.mkdir(parents=True, exist_ok=False)
    report = run_metadata(cfg, text, asr, val.info, mode="sft")
    report["total_parameters"] = sum(p.numel() for p in asr.model.parameters())
    report["trainable_parameters"] = sum(p.numel() for p in asr.model.parameters() if p.requires_grad)
    if isinstance(asr.model, peft.PeftModel):
        report["peft"] = peft.__version__
    if asr.blend:
        report["router"] = {"languages": list(LANGUAGES), "target": "train_word_fractions", "unit": "utterance"}
    if trainer.gradient_checkpointing:
        asr.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loader = DataLoader(
        selected, batch_size=trainer.batch_size, shuffle=True, collate_fn=asr.training_batch
    )
    optimizer, scheduler, steps = build_optimizer(asr.model, cfg, len(loader))
    report.update(train_data=train.info, train_selection=selection, epochs=[], optimizer_steps=steps)
    for _ in range(trainer.epochs):
        loss, stats = train_epoch(asr, loader, optimizer, scheduler, trainer)
        validate_epoch(asr, val, cfg, text, report, loss, **stats)
    return report


def zero_shot(cfg: TrainingConfig, text: TextConfig, limit: int | None = None, *, save_report: bool = True) -> dict:
    if limit is not None and limit < 1:
        raise ValueError("Лимит val должен быть положительным")
    output = check_output(cfg)
    val = SpeechDataset(Path(cfg.paths.data_dir), "val", text)
    selection = val if limit is None else Subset(val, range(min(limit, len(val))))
    asr = build_model(cfg)
    output.mkdir(parents=True, exist_ok=False)
    predictions = predict(asr, selection, cfg.trainer.eval_batch_size)
    save_predictions(predictions, text, output / "val.jsonl")
    report = run_metadata(cfg, text, asr, val.info, mode="zero_shot", limit=limit)
    report["val_reference_sha256"] = reference_hash(predictions)
    report["val"] = score_predictions(predictions, text)
    if save_report:
        write_json(output / "run.json", report)
    return report
