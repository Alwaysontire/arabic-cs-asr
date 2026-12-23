"""Подготовка переносимых выборок."""

from kedro.pipeline import node, pipeline

from src.nodes.baseline import prepare_node


def prepare_pipeline():
    return pipeline(
        [
            node(
                prepare_node,
                ["asr_dataset", "params:data", "params:text", "params:paths"],
                "baseline_info",
                name="pack_whisper_data",
                tags=["data"],
            )
        ]
    )
