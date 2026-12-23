"""Предобучение энкодера и запись ошибок реконструкции в MLflow."""

from pathlib import Path

from src.config.schemas import EncoderPretrainConfig, TrainingConfig


def pretrain_encoder_node(pretrain_encoder: dict, model: dict, paths: dict, data: dict) -> dict:
    import mlflow

    from src.training.pretrain_encoder import pretrain

    cfg = EncoderPretrainConfig(**pretrain_encoder)
    # Загружаем исходную модель на CPU. На ускоритель переходит только энкодер с временной головой.
    base = TrainingConfig(model=model, paths=paths, device="cpu", trainer={"seed": cfg.seed})
    frozen_dir = Path(data["frozen_dir"]) if data.get("frozen_dir") else None
    report = pretrain(cfg, base, frozen_dir)
    if mlflow.active_run():
        for epoch in report["epochs"]:
            mlflow.log_metrics({k: epoch[k] for k in ("train_l1", "val_l1")}, step=epoch["epoch"])
        mlflow.log_metrics({k: report[k] for k in ("best_epoch", "best_val_l1")})
    return report
