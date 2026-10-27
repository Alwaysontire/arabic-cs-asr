"""Исходный текстовый корпус для синтеза: предложения из HF / parquet / jsonl / txt"""

from __future__ import annotations

import itertools
import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from src.common.hashing import normalize_text_for_group_key, sha256_of_text
from src.config.schemas import CorpusSourceConfig

logger = logging.getLogger(__name__)

CORPUS_COLUMNS = ("text_id", "corpus", "text", "passthrough")

_SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text or "") if s.strip()]


def _iter_hf(src: CorpusSourceConfig) -> Iterator[str]:
    from datasets import load_dataset

    # streaming: из больших корпусов (UltraChat, C4) берём только первые max_items
    ds = load_dataset(src.path, src.hf_config, split=src.split, streaming=True)
    for item in itertools.islice(ds, src.max_items):
        if src.messages_field:
            for msg in item[src.messages_field]:
                yield msg["content"]
        else:
            yield item[src.text_field]


def _iter_texts(src: CorpusSourceConfig) -> Iterator[str]:
    if src.path is None:
        raise ValueError(f"Не задан synthesis.corpus.{src.name}.path")
    if src.kind == "hf":
        yield from _iter_hf(src)
        return
    path = Path(src.path).expanduser()
    if src.kind == "parquet":
        df = pd.read_parquet(path)
        # Тексты валидации/теста в синтез не берём — иначе утечка в оценку
        if "split" in df:
            df = df[df["split"] == "train"]
        yield from df[src.text_field].dropna().astype(str).head(src.max_items)
        return
    with path.open(encoding="utf-8") as f:
        lines = itertools.islice((line for line in f if line.strip()), src.max_items)
        for line in lines:
            yield json.loads(line)[src.text_field] if src.kind == "jsonl" else line


def load_corpus(
    sources: list[CorpusSourceConfig],
    *,
    min_words: int,
    max_words: int,
    max_sentences: int,
    seed: int,
) -> pd.DataFrame:
    """Предложения подходящей длины без дублей, перемешанные и обрезанные до ``max_sentences``"""

    rows, seen = [], set()
    for src in sources:
        n_before = len(rows)
        for text in _iter_texts(src):
            # passthrough-тексты уже нарезаны на высказывания — не дробим
            for sent in ([text.strip()] if src.passthrough else split_sentences(text)):
                if not min_words <= len(sent.split()) <= max_words:
                    continue
                key = sha256_of_text(normalize_text_for_group_key(sent))
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"text_id": key[:16], "corpus": src.name, "text": sent, "passthrough": src.passthrough})
        logger.info("Корпус %s: %d предложений", src.name, len(rows) - n_before)

    if not rows:
        raise ValueError("Корпус пуст: включите хотя бы один источник в synthesis.corpus (enabled: true)")
    df = pd.DataFrame(rows, columns=list(CORPUS_COLUMNS))
    return df.sample(frac=1.0, random_state=seed).head(max_sentences).reset_index(drop=True)
