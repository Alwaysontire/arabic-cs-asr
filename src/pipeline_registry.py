"""Реестр kedro-пайплайнов проекта

data_processing: реальная речь -> asr_dataset                       # один раз
synthesis:       корпус -> CS-текст -> TTS -> round-trip -> synth_dataset

Обучение / оценка / сравнение подключаются следующим этапом.
"""


from __future__ import annotations
from kedro.pipeline import Pipeline

from src.pipelines.data_processing import create_pipeline as data_processing_pipeline
from src.pipelines.synthesis import create_pipeline as synthesis_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Собирает и регистрирует все kedro-пайплайны проекта"""

    data_processing = data_processing_pipeline()
    synthesis = synthesis_pipeline()

    return {
        "data_processing": data_processing,
        "synthesis": synthesis,
        "__default__": synthesis,
    }
