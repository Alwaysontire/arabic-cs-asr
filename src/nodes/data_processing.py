"""Подготовка реальной речи и статистики по источникам и выборкам."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config.schemas import DataConfig, TextConfig
from src.data.audio import TARGET_SR
from src.data.contract import annotate_text, split_validation, to_contract
from src.data.frozen import iter_audio, load_frozen
from src.data.sources import load_source

logger = logging.getLogger(__name__)


def dataset_stats(df: pd.DataFrame) -> dict:
    """Часы, число записей и доля записей с переключениями — по источникам и сплитам"""
    records = df.assign(cs_duration=df["duration"].where(df["n_switches"] > 0, 0))

    def summarize(keys: list[str]) -> list[dict]:
        g = records.groupby(keys)
        return (
            pd.DataFrame(
                {
                    "n_utts": g.size(),
                    "hours": g["duration"].sum() / 3600,
                    "cs_hours": g["cs_duration"].sum() / 3600,
                    "cs_share": g["n_switches"].apply(lambda s: float((s > 0).mean())),
                    "cs_ratio_mean": g["cs_ratio"].mean(),
                    "sft_eligible": g["sft_eligible"].sum(),
                }
            )
            .reset_index()
            .to_dict(orient="records")
        )

    return {
        "total_hours": float(df["duration"].sum() / 3600),
        "n_utts": int(len(df)),
        "by_split": summarize(["split"]),
        "by_source_split": summarize(["source", "split"]),
        "by_dialect": df["dialect"].fillna("unknown").value_counts().to_dict(),
    }


def build_asr_dataset_node(data: dict, text: dict) -> tuple[pd.DataFrame, dict]:
    """Проверить аудио снимка или собрать внешние источники и разметить текст."""
    data_cfg, text_cfg = DataConfig(**data), TextConfig(**text)
    sources = data_cfg.enabled_sources()
    if data_cfg.frozen_dir is not None:
        if sources:
            raise ValueError("Для подключения data.sources задайте data.frozen_dir: null")
        raw = load_frozen(Path(data_cfg.frozen_dir))
        logger.info("Проверяем аудио для %d реплик", len(raw))
        durations = {uid: len(audio) / TARGET_SR for uid, audio in iter_audio(raw)}
        actual = raw["utt_id"].map(durations)
        invalid = actual.isna() | ((actual - raw["duration"]).abs() > 1 / TARGET_SR + 1e-8)
        if invalid.any():
            raise ValueError(f"Нет аудио или неверная длительность: {raw.loc[invalid, 'utt_id'].iloc[0]}")
    else:
        if not sources:
            raise ValueError("Нет включённых источников в conf/base/source.yml")
        raw = pd.concat([load_source(s, Path(data_cfg.audio_dir)) for s in sources], ignore_index=True)
        raw = raw.drop_duplicates()
        duplicates = raw["utt_id"].duplicated()
        if duplicates.any():
            raise ValueError(f"У одного utt_id разные данные: {raw.loc[duplicates, 'utt_id'].iloc[0]}")
        raw = split_validation(raw, data_cfg.val_fraction, data_cfg.seed)

    df = annotate_text(raw, text_cfg).assign(is_synthetic=False)
    empty = df["text"].str.len() == 0
    if empty.any():
        logger.warning("Пустых транскрипций после нормализации: %d", int(empty.sum()))
    if data_cfg.frozen_dir is not None:
        # В снимке сохраняем и неречевые клипы, чтобы не менять состав выборок.
        df["sft_eligible"] = df["split"].eq("train") & ~empty
    else:
        df = df.loc[~empty].copy()
    df = to_contract(df)

    stats = dataset_stats(df)
    logger.info("asr_dataset: %d записей, %.1f ч", stats["n_utts"], stats["total_hours"])
    return df, stats
