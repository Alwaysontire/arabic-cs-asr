"""Нормализация смешанного арабско-латинского текста для обучения и подсчёта WER"""

from __future__ import annotations

import re
import unicodedata

from src.config.schemas import NormalizeConfig

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۜ۟-۪ۨ-ۭ]")
_TATWEEL = "ـ"
_ALEF = re.compile(r"[آأإٱ]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
# Апостроф внутри латинского слова — часть слова (l'ordinateur, don't)
_APOSTROPHES = re.compile(r"(?<=[^\W\d_])[’'](?=[^\W\d_])")
_SPACES = re.compile(r"\s+")


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("P", "S")


def normalize_text(text: str, cfg: NormalizeConfig) -> str:
    """Канонизировать текст: NFKC, арабская орфография, регистр латиницы, пунктуация"""

    text = unicodedata.normalize("NFKC", text or "")
    if cfg.remove_diacritics:
        text = _DIACRITICS.sub("", text)
    if cfg.remove_tatweel:
        text = text.replace(_TATWEEL, "")
    if cfg.normalize_alef:
        text = _ALEF.sub("ا", text)
    if cfg.normalize_ya:
        text = text.replace("ى", "ي")
    if cfg.normalize_ta_marbuta:
        text = text.replace("ة", "ه")
    if cfg.arabic_digits:
        text = text.translate(_DIGITS)
    if cfg.lowercase_latin:
        text = text.lower()
    if cfg.remove_punct:
        text = _APOSTROPHES.sub("\x00", text)
        text = "".join(" " if _is_punct(ch) else ch for ch in text).replace("\x00", "'")
    return _SPACES.sub(" ", text).strip()
