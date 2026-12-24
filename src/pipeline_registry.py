"""Стадии подготовки данных, обучения и оценки ASR."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from src.pipelines.baseline import prepare_pipeline
from src.pipelines.data_processing import create_pipeline as data_processing_pipeline
from src.pipelines.evaluation import create_pipeline as evaluation_pipeline
from src.pipelines.inference import create_pipeline as inference_pipeline
from src.pipelines.pretrain_encoder import create_pipeline as pretrain_encoder_pipeline
from src.pipelines.training import create_pipeline as training_pipeline
from src.pipelines.training import zero_shot_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    data_processing = data_processing_pipeline()
    prepare = prepare_pipeline()
    training = training_pipeline()
    inference = inference_pipeline()
    evaluation = evaluation_pipeline()
    retraining = data_processing + prepare + training

    return {
        "data_processing": data_processing,
        "pretrain_encoder": pretrain_encoder_pipeline(),
        "zero_shot": zero_shot_pipeline(),
        "prepare_baseline": prepare,
        "training": training,
        "train_baseline": training,
        "inference": inference,
        "evaluation": evaluation,
        "baseline": training + inference + evaluation,
        "retraining": retraining,
        "full": retraining + inference + evaluation,
        "__default__": data_processing,
    }
