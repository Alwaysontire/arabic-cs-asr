"""Расчёт метрик по сохранённым предсказаниям."""

from kedro.pipeline import node, pipeline

from src.nodes.evaluation import evaluate_node


def create_pipeline():
    return pipeline(
        [
            node(
                evaluate_node,
                ["val_predictions", "train_artifact"],
                "val_metrics",
                name="evaluate_val",
                tags=["evaluation"],
            ),
        ]
    )
