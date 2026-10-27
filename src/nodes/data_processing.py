"""Нода build_asr_dataset: источники реальной речи -> asr_dataset (+ статистика)"""


from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config.schemas import DataConfig, TextConfig
from src.data.contract import annotate_text, split_validation, to_contract
from src.data.sources import load_source

logger = logging.getLogger(__name__)


def dataset_stats(df: pd.DataFrame) -> dict:
    """Часы, число записей и доля записей с переключениями — по источникам и сплитам"""
    g = df.groupby(["source", "split"])
    table = pd.DataFrame({
        "n_utts": g.size(),
        "hours": g["duration"].sum() / 3600,
        "cs_share": g["n_switches"].apply(lambda s: float((s > 0).mean())),
        "cs_ratio_mean": g["cs_ratio"].mean(),
    }).reset_index()
    return {
        "total_hours": float(df["duration"].sum() / 3600),
        "n_utts": int(len(df)),
        "by_source_split": table.to_dict(orient="records"),
        "by_dialect": df["dialect"].fillna("unknown").value_counts().to_dict(),
    }


def build_asr_dataset_node(data: dict, text: dict) -> tuple[pd.DataFrame, dict]:
    """
    Args:
        data (dict): ``params:data`` из ``conf/base/source.yml``.
        text (dict): ``params:text`` — нормализация, langid, разметка.

    Returns:
        tuple[pd.DataFrame, dict]: ``asr_dataset`` в формате
            :data:`src.data.contract.CONTRACT_COLUMNS` и ``dataset_stats``.
    """
    data_cfg, text_cfg = DataConfig(**data), TextConfig(**text)
    sources = data_cfg.enabled_sources()
    if not sources:
        raise ValueError("Нет включённых источников в conf/base/source.yml (data.sources.*.enabled)")

    raw = pd.concat([load_source(s, Path(data_cfg.audio_dir)) for s in sources], ignore_index=True)
    raw = split_validation(raw, data_cfg.val_fraction, data_cfg.seed)
    df = annotate_text(raw, text_cfg).assign(is_synthetic=False)

    empty = df["text"].str.len() == 0
    if empty.any():
        logger.warning("Пустых транскрипций после нормализации: %d — выкинуты", int(empty.sum()))
    df = to_contract(df[~empty].drop_duplicates("utt_id"))

    stats = dataset_stats(df)
    logger.info("asr_dataset: %d записей, %.1f ч", stats["n_utts"], stats["total_hours"])
    return df, stats
