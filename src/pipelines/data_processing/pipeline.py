"""data_processing: источники реальной речи -> asr_dataset + dataset_stats

Запускается один раз на проект (данные общие для всех экспериментов).
"""

from __future__ import annotations

from kedro.pipeline import Pipeline, node, pipeline

from src.nodes.data_processing import build_asr_dataset_node


def create_pipeline(**kwargs) -> Pipeline:
    """Собирает kedro-пайплайн подготовки данных"""

    return pipeline(
        [
            node(
                build_asr_dataset_node,
                inputs=["params:data", "params:text"],
                outputs=["asr_dataset", "dataset_stats"],
                name="build_asr_dataset",
                tags=["data"],
            ),
        ]
    )
