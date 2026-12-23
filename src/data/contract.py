"""Канонические колонки датасета речи и разметка текста (общая для реальных и синтетических данных)"""

from __future__ import annotations

import re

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
    "text",  # нормализованная транскрипция
    "text_markup",  # то же + токены разметки CS (по text.markup.style)
    "langs",  # пословные языки через пробел: "ar ar en ar"
    "n_switches",
    "cs_ratio",
    "dialect",
    "speaker",
    "translation",
    "is_synthetic",
    "raw_text",  # исходная транскрипция, включая служебные пометки
    "sft_eligible",
    "source_split",
    "label_provenance",
    "group",
    "dedup_group",
    "ref_sha256",
    "pcm16k_sha256",
    "start_s",
    "end_s",
    "parquet_row",
    "audio_column",
    "recording_start_s",
    "recording_end_s",
    "original_audio_path",
    "language_pair",
    "text_mixed_script",  # исходный признак до удаления пометок
)

_ANNOTATIONS = {
    "ArzEn": re.compile(r"\[(?:HES|LAUGHTER|HUM|COUGH|NOISE|LAUGH|BREATH)\]"),
    "SCC": re.compile(r"\[unclear\]|<Overlapping spe5?ech>"),
}


def annotate_text(df: pd.DataFrame, text_cfg: TextConfig, raw_col: str = "raw_text") -> pd.DataFrame:
    """Нормализация + пословные языки + разметка + статистика переключений"""

    df = df.copy()
    raw = df[raw_col].copy()
    if "source" in df:
        for source, pattern in _ANNOTATIONS.items():
            mask = df["source"] == source
            raw.loc[mask] = raw.loc[mask].str.replace(pattern, " ", regex=True)
    texts = [normalize_text(t, text_cfg.normalize) for t in raw]
    langs = [tag_words(t.split(), text_cfg.langid) for t in texts]
    stats = [cs_stats(lg) for lg in langs]

    df["text"] = texts
    df["text_markup"] = [
        apply_markup(t.split(), lg, text_cfg.markup) for t, lg in zip(texts, langs, strict=True)
    ]
    df["langs"] = [" ".join(lg) for lg in langs]
    df["n_switches"] = [s["n_switches"] for s in stats]
    df["cs_ratio"] = [s["cs_ratio"] for s in stats]
    if "translation" in df:
        df["translation"] = [
            normalize_text(t, text_cfg.normalize) if isinstance(t, str) else None for t in df["translation"]
        ]
    return df


def split_validation(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Отрезать validation от train у источников без validation; по спикерам, если они известны"""

    df = df.copy()
    rng = np.random.default_rng(seed)
    for _, g in df.groupby("source"):
        if (g["split"] == "validation").any() or fraction <= 0:
            continue
        train = g[g["split"] == "train"]
        if len(train) < 2:
            continue
        if train["speaker"].notna().all():
            speakers = train["speaker"].unique()
            if len(speakers) < 2:
                continue
            val_speakers = set(
                rng.choice(speakers, size=max(1, int(len(speakers) * fraction)), replace=False)
            )
            idx = train.index[train["speaker"].isin(val_speakers)]
        else:
            idx = rng.choice(train.index, size=max(1, int(len(train) * fraction)), replace=False)
        df.loc[idx, "split"] = "validation"
    return df


def to_contract(df: pd.DataFrame) -> pd.DataFrame:
    missing = {column: None for column in CONTRACT_COLUMNS if column not in df}
    return df.assign(**missing)[list(CONTRACT_COLUMNS)].reset_index(drop=True)
