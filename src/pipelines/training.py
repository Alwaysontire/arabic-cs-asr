"""Обучение на подготовленных train и val."""

from kedro.pipeline import node, pipeline

from src.nodes.training import train_node, zero_shot_node


def zero_shot_pipeline():
    return pipeline([
        node(
            zero_shot_node,
            ["params:model", "params:training", "params:paths", "params:text"],
            "train_artifact",
            name="zero_shot_val",
        )
    ])


def create_pipeline():
    return pipeline(
        [
            node(
                train_node,
                ["baseline_info", "params:model", "params:training", "params:paths", "params:text"],
                "train_artifact",
                name="fit_whisper",
                tags=["training"],
            ),
        ]
    )
