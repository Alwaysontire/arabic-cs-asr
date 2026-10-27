"""Канонические колонки датасета речи и разметка текста (общая для реальных и синтетических данных)"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config.schemas import TextConfig
from src.text.langid import cs_stats, tag_words
from src.text.markup import apply_markup
from src.text.normalize import normalize_text

CONTRACT_COLUMNS: tuple[str, ...] = (
    "utt_id",
    "source",
    "split",
    "audio_path",
    "duration",
    "text",            # нормализованная транскрипция
    "text_markup",     # то же + токены разметки CS (по text.markup.style)
    "langs",           # пословные языки через пробел: "ar ar en ar"
    "n_switches",
    "cs_ratio",
    "dialect",
    "speaker",
    "translation",
    "is_synthetic",
)


def annotate_text(df: pd.DataFrame, text_cfg: TextConfig, raw_col: str = "raw_text") -> pd.DataFrame:
    """Нормализация + пословные языки + разметка + статистика переключений"""

    df = df.copy()
    texts = [normalize_text(t, text_cfg.normalize) for t in df[raw_col]]
    langs = [tag_words(t.split(), text_cfg.langid) for t in texts]
    stats = [cs_stats(lg) for lg in langs]

    df["text"] = texts
    df["text_markup"] = [apply_markup(t.split(), lg, text_cfg.markup) for t, lg in zip(texts, langs)]
    df["langs"] = [" ".join(lg) for lg in langs]
    df["n_switches"] = [s["n_switches"] for s in stats]
    df["cs_ratio"] = [s["cs_ratio"] for s in stats]
    if "translation" in df:
        df["translation"] = [normalize_text(t, text_cfg.normalize) if isinstance(t, str) else None for t in df["translation"]]
    return df


def split_validation(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Отрезать validation от train у источников без validation; по спикерам, если они известны"""

    df = df.copy()
    rng = np.random.default_rng(seed)
    for source, g in df.groupby("source"):
        if (g["split"] == "validation").any() or fraction <= 0:
            continue
        train = g[g["split"] == "train"]
        if train.empty:
            continue
        if train["speaker"].notna().all() and train["speaker"].nunique() >= 10:
            speakers = train["speaker"].unique()
            val_speakers = set(rng.choice(speakers, size=max(1, int(len(speakers) * fraction)), replace=False))
            idx = train.index[train["speaker"].isin(val_speakers)]
        else:
            idx = rng.choice(train.index, size=max(1, int(len(train) * fraction)), replace=False)
        df.loc[idx, "split"] = "validation"
    return df


def to_contract(df: pd.DataFrame) -> pd.DataFrame:
    for col in CONTRACT_COLUMNS:
        if col not in df:
            df[col] = None
    return df[list(CONTRACT_COLUMNS)].reset_index(drop=True)
