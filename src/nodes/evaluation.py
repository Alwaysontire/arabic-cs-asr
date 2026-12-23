"""Проверка состава val и итоговый отчёт Kedro."""

from pathlib import Path

import pandas as pd

from src.common.hashing import sha256_of_file
from src.config.schemas import TextConfig
from src.evaluation import metrics
from src.evaluation.validation import reference_hash, score_predictions


def evaluate_node(val_predictions: pd.DataFrame, train_artifact: dict) -> dict:
    if (
        len(val_predictions) != train_artifact["val_data"]["n"]
        or reference_hash(val_predictions) != train_artifact["val_reference_sha256"]
    ):
        raise ValueError("ID или эталоны предсказаний не совпадают с val этого запуска")
    scores = score_predictions(val_predictions, TextConfig(**train_artifact["text"]))
    return {
        **scores,
        "best_epoch": train_artifact["best_epoch"],
        "val_sha256": train_artifact["val_data"]["sha256"],
        "metrics_sha256": sha256_of_file(Path(metrics.__file__)),
    }
