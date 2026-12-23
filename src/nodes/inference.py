"""Независимый прогон лучшего чекпойнта на val."""

from pathlib import Path

import pandas as pd

from src.config.schemas import TextConfig, TrainingConfig
from src.training.datasets import SpeechDataset


def inference_node(
    train_artifact: dict, baseline_info: dict, model: dict, training: dict, paths: dict
) -> pd.DataFrame:
    from src.prediction.infer import predict
    from src.training.model import build_model

    cfg = TrainingConfig(model=model, paths=paths, **training)
    if train_artifact["val_data"]["sha256"] != baseline_info["val"]["sha256"]:
        raise ValueError("Выборка val отличается от использованной при обучении")
    text = TextConfig(**train_artifact["text"])
    val = SpeechDataset(Path(cfg.paths.data_dir), "val", text, baseline_info)
    asr = build_model(cfg, Path(cfg.paths.output_dir) / "best")
    return predict(asr, val, cfg.trainer.eval_batch_size)
