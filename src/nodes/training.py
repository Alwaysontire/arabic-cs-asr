"""Обучение ASR и запись метрик эпох в MLflow."""

from src.config.schemas import TextConfig, TrainingConfig


def zero_shot_node(model: dict, training: dict, paths: dict, text: dict) -> dict:
    """Оценка на всём val. Kedro сохраняет run.json через train_artifact."""
    import mlflow

    from src.training.run import zero_shot

    cfg = TrainingConfig(model=model, paths=paths, **training)
    report = zero_shot(cfg, TextConfig(**text), save_report=False)
    if mlflow.active_run():
        mlflow.log_metrics({f"val_{k}": v for k, v in report["val"]["overall"].items() if v is not None})
    return report


def train_node(baseline_info: dict, model: dict, training: dict, paths: dict, text: dict) -> dict:
    from src.training.run import fit

    cfg = TrainingConfig(model=model, paths=paths, **training)
    report = fit(cfg, TextConfig(**text), baseline_info)
    log_training(report)
    return report


def log_training(report: dict) -> None:
    import mlflow

    if not mlflow.active_run():
        return
    for epoch in report["epochs"]:
        scores = {f"val_{k}": v for k, v in epoch["val"]["overall"].items() if v is not None}
        train = {k: v for k, v in epoch.items() if k not in ("epoch", "val")}
        mlflow.log_metrics({**train, **scores}, step=epoch["epoch"])
    summary = {"best_wer": report["best_wer"], "best_epoch": report["best_epoch"]}
    if "benchmark" in report:
        scores = report["benchmark"]["overall"]
        summary.update({f"benchmark_{k}": v for k, v in scores.items() if v is not None})
    mlflow.log_metrics(summary)
