"""Пайплайн synthesis: корпус -> CS-текст -> TTS -> round-trip -> synth_dataset"""

from src.pipelines.synthesis.pipeline import create_pipeline

__all__ = ["create_pipeline"]
