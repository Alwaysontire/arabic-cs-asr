"""Голоса-промпты для zero-shot клонирования: ручной список + автоподбор из реальных данных"""

from __future__ import annotations

import logging

import pandas as pd

from src.config.schemas import PromptsConfig

logger = logging.getLogger(__name__)

PROMPT_COLUMNS = ("name", "wav", "text", "dialect", "duration", "origin")


def select_prompts(asr_dataset: pd.DataFrame, cfg: PromptsConfig, seed: int) -> pd.DataFrame:
    """Промпты: ручные + лучшие клипы train-сплита (по длительности, с CS — в приоритете)

    Один-два промпта на спикера: разнообразие голосов важнее числа клипов.
    Берём только train — голоса теста в синтетике давали бы утечку.
    """
    rows = [{**p.model_dump(), "duration": None, "origin": "manual"} for p in cfg.manual]

    mining = cfg.from_dataset
    if mining.enabled and not asr_dataset.empty:
        df = asr_dataset[
            (asr_dataset["split"] == "train")
            & asr_dataset["duration"].between(mining.min_duration, mining.max_duration)
            & (asr_dataset["text"].str.split().str.len() >= 5)
        ]
        if mining.sources is not None:
            df = df[df["source"].isin(mining.sources)]
        df = df.sample(frac=1.0, random_state=seed)
        if mining.prefer_cs:
            df = df.sort_values("n_switches", ascending=False, kind="stable")
        speaker = df["speaker"].fillna(df["utt_id"])
        df = df[speaker.groupby(speaker).cumcount() < mining.max_per_speaker]
        dialect = df["dialect"].fillna("unknown")
        df = df[dialect.groupby(dialect).cumcount() < mining.max_per_dialect]
        for r in df.itertuples(index=False):
            rows.append({"name": r.utt_id, "wav": r.audio_path, "text": r.text, "dialect": r.dialect,
                         "duration": r.duration, "origin": "dataset"})

    prompts = pd.DataFrame(rows, columns=list(PROMPT_COLUMNS))
    if prompts.empty:
        raise ValueError(
            "Нет голосов-промптов: задайте synthesis.tts.prompts.manual "
            "или соберите asr_dataset (kedro run --pipeline data_processing)"
        )
    logger.info("Промптов: %d, по диалектам: %s", len(prompts), prompts["dialect"].fillna("unknown").value_counts().to_dict())
    return prompts
