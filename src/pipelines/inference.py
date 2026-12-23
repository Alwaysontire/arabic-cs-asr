"""Распознавание val по сохранённому чекпойнту."""

from kedro.pipeline import node, pipeline

from src.nodes.inference import inference_node


def create_pipeline():
    return pipeline(
        [
            node(
                inference_node,
                ["train_artifact", "baseline_info", "params:model", "params:training", "params:paths"],
                "val_predictions",
                name="transcribe_val",
                tags=["inference"],
            ),
        ]
    )
