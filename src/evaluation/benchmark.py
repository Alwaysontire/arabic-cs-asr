"""Итоговая оценка чекпойнта, выбранного по WER на val."""

import logging
from pathlib import Path

from src.common.io import write_json
from src.common.paths import atomic_write
from src.config.schemas import TextConfig, TrainingConfig
from src.evaluation.validation import reference_hash, score_predictions
from src.prediction.infer import predict
from src.training.datasets import SpeechDataset
from src.training.model import build_model

logger = logging.getLogger(__name__)


def evaluate_best(cfg: TrainingConfig, text: TextConfig, benchmark: SpeechDataset, report: dict) -> dict:
    output = Path(cfg.paths.output_dir)
    asr = build_model(cfg, output / "best")
    predictions = predict(asr, benchmark, cfg.trainer.eval_batch_size, split="benchmark")
    if predictions.utt_id.tolist() != benchmark.table["utt_id"].to_pylist():
        raise ValueError("ID предсказаний не совпадают с benchmark")
    result = {
        **score_predictions(predictions, text),
        "best_epoch": report["best_epoch"],
        "data": benchmark.info,
        "reference_sha256": reference_hash(predictions),
        "metrics_sha256": report["metrics_sha256"],
    }
    with atomic_write(output / "predictions/benchmark.parquet") as file:
        predictions.to_parquet(file, index=False)
    write_json(output / "metrics/benchmark.json", result)
    logger.info("Benchmark, эпоха %d: %s", report["best_epoch"], result["overall"])
    return result
