"""Явная разметка переключений языка в тексте таргета и её снятие"""

from __future__ import annotations

import re

from src.config.schemas import MarkupConfig
from src.text.langid import FOREIGN

_SPECIAL = re.compile(r"<\|[^|>]*\|>")
_SPACES = re.compile(r"\s+")


def apply_markup(words: list[str], langs: list[str], cfg: MarkupConfig) -> str:
    """Собрать текст таргета с токенами разметки по пословным языкам"""

    if cfg.style == "none" or not words:
        return " ".join(words)

    out: list[str] = []
    prev: str | None = None
    for word, lang in zip(words, langs):
        if prev is not None and lang != prev:
            if cfg.style == "switch":
                out.append(cfg.switch_token)
            elif prev in FOREIGN:
                out.append(cfg.close_token)
        if cfg.style == "span" and lang in FOREIGN and lang != prev:
            out.append(cfg.open_tokens[lang])
        out.append(word)
        prev = lang
    if cfg.style == "span" and prev in FOREIGN:
        out.append(cfg.close_token)
    return " ".join(out)


def strip_markup(text: str, cfg: MarkupConfig) -> str:
    """Убрать токены разметки (любого стиля) — для WER и прочих метрик по словам"""
    for tok in cfg.all_tokens():
        text = text.replace(tok, " ")
    return _SPACES.sub(" ", text).strip()


def clean_decoded(text: str, keep: list[str]) -> str:
    """Убрать служебные токены Whisper (``<|ar|>``, ``<|endoftext|>`` ...), оставив токены разметки"""
    keep_set = set(keep)
    text = _SPECIAL.sub(lambda m: f" {m.group(0)} " if m.group(0) in keep_set else " ", text)
    return _SPACES.sub(" ", text).strip()


def markup_switch_positions(text: str, cfg: MarkupConfig) -> list[int]:
    """Позиции переключений по токенам разметки: индекс слова, перед которым стоит токен"""

    positions: list[int] = []
    n_words = 0
    tokens = set(cfg.all_tokens())
    for piece in text.split():
        if piece in tokens:
            # Закрывающий токен в конце строки переключения не означает
            if not positions or positions[-1] != n_words:
                positions.append(n_words)
        else:
            n_words += 1
    return [p for p in positions if 0 < p < n_words]
