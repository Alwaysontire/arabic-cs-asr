import json
import shutil
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import torch

from src.config.schemas import TextConfig, TrainingConfig
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS
from src.training.data import prepare_baseline, select_rows
from src.training.datasets import SpeechDataset


@pytest.mark.parametrize("env,root", [("local", "data"), ("smoke", "data/smoke")])
def test_training_config(monkeypatch, env, root):
    from omegaconf import OmegaConf

    model = OmegaConf.load("conf/base/parameters_model.yml")["model"]
    source = OmegaConf.load("conf/base/parameters_training.yml")["training"]
    monkeypatch.setenv("WHISPER_MODEL", "ignored")
    monkeypatch.setenv("WHISPER_REVISION", "ignored")
    monkeypatch.setenv("RUN_NAME", "test-run")
    loader = CONFIG_LOADER_CLASS(conf_source="conf", env=env, **CONFIG_LOADER_ARGS)
    params = loader["parameters"]
    assert {"synthesis", "reporting"}.isdisjoint(params)
    assert {"model", "paths"}.isdisjoint(params["training"])
    cfg = TrainingConfig(model=params["model"], paths=params["paths"], **params["training"])
    assert cfg.model.model_name_or_path == model["model_name_or_path"]
    assert cfg.model.revision == model.get("revision", "main")
    assert cfg.paths.data_dir == f"{root}/processed/baseline"
    assert cfg.paths.output_dir == "runs/train/test-run"
    catalog = loader["catalog"]
    assert {"asr_dataset_optional", "speaker_prompts", "synth_dataset", "synth_report"}.isdisjoint(catalog)
    assert catalog["baseline_info"]["filepath"] == f"{cfg.paths.data_dir}/info.json"
    assert catalog["train_artifact"]["filepath"] == f"{cfg.paths.output_dir}/run.json"
    assert catalog["val_predictions"]["filepath"] == f"{cfg.paths.output_dir}/predictions/val.parquet"
    assert catalog["val_metrics"]["filepath"] == f"{cfg.paths.output_dir}/metrics/val.json"
    assert cfg.trainer.batch_size == source["trainer"]["batch_size"]
    assert cfg.evaluate_benchmark is True
    mode = "lora" if cfg.model.lora.enabled else "full"
    assert cfg.optimizer.learning_rate == source["optimizer"]["learning_rate"][mode]
    assert cfg.scheduler.warmup_ratio == source["scheduler"]["warmup_ratio"]


def test_experiment_overrides(tmp_path):
    shutil.copytree("conf/base", tmp_path / "base")
    env = tmp_path / "experiment"
    env.mkdir()
    (env / "parameters_paths.yml").write_text("paths:\n  data_dir: custom/input\n")
    overrides = {
        "model": {"model_name_or_path": "openai/whisper-small"},
        "training": {"trainer": {"batch_size": 1}},
        "paths": {"output_dir": "custom/output"},
    }
    loader = CONFIG_LOADER_CLASS(
        conf_source=str(tmp_path), env="experiment", runtime_params=overrides, **CONFIG_LOADER_ARGS
    )
    catalog = loader["catalog"]
    params = loader["parameters"]
    assert params["paths"] == {"data_dir": "custom/input", "output_dir": "custom/output"}
    assert catalog["baseline_info"]["filepath"] == "custom/input/info.json"
    assert catalog["train_artifact"]["filepath"] == "custom/output/run.json"
    assert catalog["val_metrics"]["filepath"] == "custom/output/metrics/val.json"
    assert params["model"]["model_name_or_path"] == "openai/whisper-small"
    assert params["training"]["trainer"]["batch_size"] == 1
    assert "epochs" in params["training"]["trainer"]


@pytest.mark.parametrize(
    "column,value",
    [
        ("duration", 30.1),
        ("sft_eligible", False),
        ("label_provenance", "weak"),
        ("source_split", "test"),
        ("is_synthetic", True),
        ("text", ""),
    ],
)
def test_train_filter(examples, column, value):
    df = examples
    df.loc[0, column] = value
    assert select_rows(df, "train").utt_id.tolist() == ["1"]
    assert select_rows(df, "val").utt_id.tolist() == ["2"]
    with pytest.raises(ValueError):
        select_rows(df, "benchmark")


def test_no_silent_validation_filter(examples):
    df = examples
    df.loc[2, "duration"] = 31.0
    with pytest.raises(ValueError):
        select_rows(df, "val")


@pytest.mark.parametrize(
    "column,value",
    [("source_split", "train"), ("sft_eligible", True), ("duration", 31), ("text", ""), ("utt_id", "0")],
)
def test_invalid_benchmark_stops_packing(examples, tmp_path, column, value):
    examples.loc[3, column] = value
    with pytest.raises(ValueError, match="benchmark|utt_id"):
        prepare_baseline(examples, tmp_path, TextConfig())
    assert not list(tmp_path.glob("*.arrow"))


def test_portable_data(prepared):
    train = SpeechDataset(prepared, "train", TextConfig())
    assert len(train) == 2
    for row in train:
        assert row["text"] == ("a b" if row["utt_id"] == "1" else "a")
        assert np.all(row["audio"] == int(row["utt_id"]) / 32768)
    assert len(SpeechDataset(prepared, "val", TextConfig())) == 1
    benchmark = SpeechDataset(prepared, "benchmark", TextConfig())
    assert len(benchmark) == 1 and benchmark[0]["utt_id"] == "3"
    assert np.all(benchmark[0]["audio"] == 3 / 32768)


def test_corrupt_cache(prepared):
    with (prepared / "val.arrow").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="val.arrow"):
        SpeechDataset(prepared, "val", TextConfig())


def test_log_final_benchmark(monkeypatch):
    import mlflow

    from src.nodes.training import log_training

    logged = []
    monkeypatch.setattr(mlflow, "active_run", lambda: True)
    monkeypatch.setattr(mlflow, "log_metrics", lambda scores, step=None: logged.append((scores, step)))
    log_training({
        "epochs": [{"epoch": 1, "val": {"overall": {"wer": 0.1}}}],
        "best_epoch": 1,
        "best_wer": 0.1,
        "benchmark": {"overall": {"wer": 0.25, "cs_recall": None, "cer": 0.0}},
    })
    assert logged == [
        ({"val_wer": 0.1}, 1),
        ({"best_epoch": 1, "best_wer": 0.1, "benchmark_wer": 0.25, "benchmark_cer": 0.0}, None),
    ]


def test_training_with_old_cache(prepared, local_whisper):
    from src.training.run import fit

    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
        trainer={"epochs": 1},
    )
    info = json.loads((prepared / "info.json").read_text())
    del info["benchmark"]
    (prepared / "benchmark.arrow").unlink()
    with pytest.raises(ValueError, match="benchmark.*prepare_baseline"):
        fit(cfg, TextConfig(), info)
    assert not (prepared / "sft").exists()
    cfg.evaluate_benchmark = False
    assert "benchmark" not in fit(cfg, TextConfig(), info)
    assert not (prepared / "sft/metrics/benchmark.json").exists()


def test_benchmark_once_after_best_epoch(prepared, local_whisper, examples, monkeypatch):
    from src.training.model import WhisperASR
    from src.training.run import fit

    examples.loc[4] = examples.loc[3]
    samples = np.full(8000, 4, dtype="<i2")
    examples.loc[4, ["utt_id", "source", "source_split", "pcm16k_sha256"]] = [
        "4", "Perle", "external_benchmark", sha256(samples.tobytes()).hexdigest()
    ]
    info = prepare_baseline(examples, prepared, TextConfig())
    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
        trainer={"epochs": 2, "eval_batch_size": 2},
        scheduler={"warmup_ratio": 0.0},
    )
    weights = []

    def transcribe(asr, inputs):
        weights.append(asr.model.model.decoder.embed_tokens.weight.detach().clone())
        # На val первая эпоха идеальна, вторая хуже. Затем ожидаем один батч benchmark.
        return [["اهلا b"], [""], ["a b", "a b"]][len(weights) - 1]

    monkeypatch.setattr(WhisperASR, "transcribe", transcribe)
    report = fit(cfg, TextConfig(), info)
    assert len(weights) == 3 and not torch.equal(weights[0], weights[1])
    assert torch.equal(weights[0], weights[2])
    assert report["best_epoch"] == report["benchmark"]["best_epoch"] == 1
    assert report["benchmark"]["overall"]["wer"] == 0
    assert set(report["benchmark"]["by_source"]) == {"fixture", "Perle"}
    predictions = pd.read_parquet(prepared / "sft/predictions/benchmark.parquet")
    assert sorted(predictions.utt_id) == ["3", "4"]


def test_training_graph():
    from src.pipeline_registry import register_pipelines

    pipelines = register_pipelines()
    assert "synthesis" not in pipelines
    assert pipelines["__default__"] is pipelines["data_processing"]
    assert pipelines["prepare_baseline"].inputs() == {
        "asr_dataset", "params:data", "params:text", "params:paths"
    }
    for stage in ("training", "inference"):
        assert {"params:model", "params:training", "params:paths"} <= pipelines[stage].inputs()
    assert pipelines["training"].outputs() == {"train_artifact"}
    assert pipelines["inference"].outputs() == {"val_predictions"}
    assert pipelines["evaluation"].outputs() == {"val_metrics"}
    assert "baseline_info" not in pipelines["evaluation"].inputs()
    assert [n.name for n in pipelines["full"].nodes] == [
        "build_asr_dataset",
        "pack_whisper_data",
        "fit_whisper",
        "transcribe_val",
        "evaluate_val",
    ]
    assert "baseline_info" in pipelines["baseline"].inputs()
    assert "asr_dataset" not in pipelines["baseline"].inputs()


def test_whisper_batches(prepared, local_whisper):
    from src.training.model import build_model

    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
    )
    asr = build_model(cfg)
    model, processor, collator = asr.model, asr.processor, asr.collator
    data = SpeechDataset(prepared, "train", TextConfig())
    with pytest.raises(ValueError, match="Слишком длинная цель Whisper"):
        collator.validate_targets(data, max_positions=3)
    rows = sorted(data, key=lambda row: row["utt_id"])
    inputs, labels = collator.training_batch(rows)
    audio, refs = collator.inference_batch(rows)
    assert torch.equal(inputs["input_features"], audio["input_features"])
    assert "labels" not in audio and "decoder_input_ids" not in audio
    assert [r["utt_id"] for r in refs] == ["0", "1"]
    tok = processor.tokenizer
    assert tok.prefix_tokens[0] == model.config.decoder_start_token_id
    assert labels[0, :3].tolist() == tok.prefix_tokens[1:]
    assert labels[0, 4:].tolist() == [tok.eos_token_id, -100, -100]


def test_train_and_zero_shot(prepared, local_whisper):
    from transformers import WhisperForConditionalGeneration

    from src.nodes.evaluation import evaluate_node
    from src.nodes.inference import inference_node
    from src.training.run import fit, zero_shot

    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
        trainer={"epochs": 1, "batch_size": 1, "gradient_accumulation_steps": 3},
    )
    info = json.loads((prepared / "info.json").read_text())
    result = fit(cfg, TextConfig(), info)
    assert result["best_epoch"] == 1
    assert result["epochs"][0]["val"]["overall"]["n_utts"] == 1
    assert result["benchmark"]["overall"]["n_utts"] == 1
    assert result["benchmark"]["by_source"]["fixture"]["n_utts"] == 1
    assert result["benchmark"]["data"] == info["benchmark"]
    assert "benchmark" not in result["epochs"][0]
    assert json.loads((prepared / "sft/metrics/benchmark.json").read_text()) == result["benchmark"]
    assert result["epochs"][0]["val"]["overall"]["markup_f1"] is None
    trained = WhisperForConditionalGeneration.from_pretrained(prepared / "sft/best")
    original = WhisperForConditionalGeneration.from_pretrained(local_whisper)
    assert not torch.equal(
        original.model.decoder.embed_tokens.weight, trained.model.decoder.embed_tokens.weight
    )
    (prepared / "train.arrow").unlink()
    training = cfg.model_dump(exclude={"model", "paths"})
    paths = cfg.paths.model_dump()
    with pytest.raises(ValueError, match="val"):
        inference_node(result, {**info, "val": {"sha256": "wrong"}}, cfg.model.model_dump(), training, paths)
    cfg.model.model_name_or_path = str(prepared / "missing")
    predictions = inference_node(result, info, cfg.model.model_dump(), training, paths)
    assert predictions.utt_id.tolist() == ["2"]
    cfg.model.model_name_or_path = str(local_whisper)
    cfg.paths.output_dir = str(prepared / "zero")
    report = zero_shot(cfg, TextConfig())
    assert "benchmark" not in report
    assert report["val"]["by_source"]["fixture"]["n_utts"] == 1
    assert not (prepared / "zero/best").exists()
    (prepared / "val.arrow").unlink()
    metrics = evaluate_node(predictions, result)
    assert metrics["overall"] == result["epochs"][0]["val"]["overall"]
    with pytest.raises(ValueError, match="val"):
        evaluate_node(predictions.assign(utt_id="other"), result)


def test_ctc_sft_and_reload(examples, prepared, local_encoder):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    from src.nodes.evaluation import evaluate_node
    from src.nodes.inference import inference_node
    from src.training.run import fit, zero_shot

    df = examples
    # 13 одинаковых символов требуют 25 кадров, в 0,5 с помещаются только 24.
    df.loc[0, "text"] = "a" * 13
    df.loc[1, "text"] = "اهلا b été"
    df.loc[2, "text"] = "سلام z"
    df.loc[3, "text"] = "q"
    df.loc[3, "langs"] = "en"
    info = prepare_baseline(df, prepared, TextConfig())
    (prepared / "info.json").write_text(json.dumps(info))
    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_encoder)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
        trainer={"epochs": 1, "batch_size": 2},
    )
    with pytest.raises(ValueError, match="CTC-головы"):
        zero_shot(cfg, TextConfig())
    result = fit(cfg, TextConfig(), info)
    assert result["architecture"] == "Wav2Vec2ForCTC"
    assert result["benchmark"]["overall"]["n_utts"] == 1
    assert result["decode"] == {"method": "ctc_greedy"}
    assert result["train_data"]["n"] == 2
    assert result["train_selection"] == {
        "n": 1,
        "hours": 0.5 / 3600,
        "excluded_hours": 0.5 / 3600,
        "unalignable": [{"utt_id": "0", "duration": 0.5}],
    }
    assert np.isfinite(result["epochs"][0]["train_loss"])
    best = prepared / "sft/best"
    tokenizer = Wav2Vec2Processor.from_pretrained(best).tokenizer
    assert set("اهلاbé") <= tokenizer.get_vocab().keys()
    assert "z" not in tokenizer.get_vocab()
    assert "q" not in tokenizer.get_vocab()
    assert Wav2Vec2ForCTC.from_pretrained(best).lm_head.out_features == len(tokenizer)
    (prepared / "train.arrow").unlink()
    cfg.model.model_name_or_path = "unused"
    training = cfg.model_dump(exclude={"model", "paths"})
    predictions = inference_node(result, info, cfg.model.model_dump(), training, cfg.paths.model_dump())
    assert evaluate_node(predictions, result)["overall"] == result["epochs"][0]["val"]["overall"]
    cfg.model.model_name_or_path = str(best)
    cfg.paths.output_dir = str(prepared / "zero")
    assert zero_shot(cfg, TextConfig())["val"]["overall"] == result["epochs"][0]["val"]["overall"]


def test_ctc_padding_and_repeats(prepared, local_encoder, monkeypatch):
    from types import SimpleNamespace

    from src.training.model import build_model

    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_encoder)},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(prepared / "sft")},
    )
    data = SpeechDataset(prepared, "train", TextConfig())
    asr = build_model(cfg, train=data)
    rows = sorted(data, key=lambda row: row["utt_id"])
    rows[0]["audio"] = rows[0]["audio"][:1360]  # 4 кадра
    inputs, labels = asr.collator.training_batch(rows)
    assert labels[0, 1:].tolist() == [-100, -100]
    assert inputs.attention_mask.sum(-1).tolist() == [1360, 8000]
    assert torch.isfinite(asr.loss_sum(inputs, labels, 4))
    tok = asr.processor.tokenizer
    a, b = tok.convert_tokens_to_ids(["a", "b"])
    ids = torch.tensor([[a, a, tok.pad_token_id, a] + [b] * 20] * 2)
    logits = torch.nn.functional.one_hot(ids, num_classes=len(tok)).float()
    monkeypatch.setattr(asr.model, "forward", lambda **kwargs: SimpleNamespace(logits=logits))
    assert asr.transcribe(inputs) == ["aa", "aab"]


def test_unsupported_architecture(tmp_path):
    from transformers import BertConfig

    from src.training.model import build_model

    BertConfig().save_pretrained(tmp_path)
    cfg = TrainingConfig(
        model={"model_name_or_path": str(tmp_path)},
        device="cpu",
        paths={"data_dir": str(tmp_path), "output_dir": str(tmp_path / "sft")},
    )
    with pytest.raises(ValueError, match="Архитектура bert"):
        build_model(cfg)
