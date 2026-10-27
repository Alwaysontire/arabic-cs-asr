"""Пословная разметка языка: ar / en / fr

Арабская графика -> ``ar``. Латинские отрезки (подряд идущие латинские слова) — одна
вставка, язык определяется на весь отрезок: так надёжнее, чем по отдельным словам.
Цифры и прочее наследуют язык соседей. Арабизи (арабский латиницей) эвристика
не отличает от вставки — для диалектов с арабизи нужен отдельный классификатор.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from src.config.schemas import LangIdConfig

logger = logging.getLogger(__name__)

FOREIGN = ("en", "fr")

_FR_CHARS = set("éèêëàâîïôûùüÿçœæ")
_FR_WORDS = frozenset(
    "le la les des une un du de et est sont pour avec dans sur pas je tu il elle nous vous ils elles "
    "c'est qu'il ce cette ces mais ou très bien merci bonjour d'accord oui non alors donc parce que qui "
    "mon ton son ma ta sa mes vos nos au aux par plus moins aussi déjà encore toujours voilà ça comme".split()
)
_EN_WORDS = frozenset(
    "the a an and is are was were to of in on for with this that it you i we they my your our not "
    "please thanks thank okay ok yes no can do does did have has will would should could just so "
    "but or if what when where how why because about from at by be been all any some".split()
)


def script_of(word: str) -> str:
    """Графика слова по большинству букв: arabic / latin / other"""
    arabic = latin = 0
    for ch in word:
        o = ord(ch)
        if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF or 0xFB50 <= o <= 0xFEFF:
            arabic += 1
        elif ch.isalpha() and (ch.isascii() or 0x00C0 <= o <= 0x024F):
            latin += 1
    if arabic == latin == 0:
        return "other"
    return "arabic" if arabic >= latin else "latin"


@lru_cache(maxsize=1)
def _lingua_detector():
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        logger.warning("lingua не установлен — латинские вставки размечаются эвристикой")
        return None
    return LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.FRENCH).build()


def _heuristic_lang(words: list[str], default: str) -> str:
    fr = sum(2 * any(c in _FR_CHARS for c in w) + (w in _FR_WORDS) for w in words)
    en = sum(w in _EN_WORDS for w in words)
    if fr == en:
        return default
    return "fr" if fr > en else "en"


def _span_lang(words: list[str], cfg: LangIdConfig) -> str:
    if cfg.latin_backend == "lingua" and len(words) >= cfg.lingua_min_words:
        detector = _lingua_detector()
        if detector is not None:
            lang = detector.detect_language_of(" ".join(words))
            if lang is not None:
                return "fr" if lang.name == "FRENCH" else "en"
    return _heuristic_lang(words, cfg.default_latin)


def tag_words(words: list[str], cfg: LangIdConfig) -> list[str]:
    """Язык каждого слова: ``ar`` / ``en`` / ``fr``"""

    scripts = [script_of(w) for w in words]
    langs: list[str | None] = [None] * len(words)

    i = 0
    while i < len(words):
        if scripts[i] == "arabic":
            langs[i] = "ar"
            i += 1
        elif scripts[i] == "latin":
            j = i
            while j < len(words) and scripts[j] == "latin":
                j += 1
            lang = _span_lang([w.lower() for w in words[i:j]], cfg)
            langs[i:j] = [lang] * (j - i)
            i = j
        else:
            i += 1

    # «other» (цифры, символы) наследует язык предыдущего слова, в начале — следующего
    for i in range(len(langs)):
        if langs[i] is None and i > 0:
            langs[i] = langs[i - 1]
    for i in range(len(langs) - 1, -1, -1):
        if langs[i] is None:
            langs[i] = langs[i + 1] if i + 1 < len(langs) else "ar"
    return langs  # type: ignore[return-value]


def switch_points(langs: list[str]) -> list[int]:
    """Индексы слов, перед которыми меняется язык"""
    return [i for i in range(1, len(langs)) if langs[i] != langs[i - 1]]


def cs_stats(langs: list[str]) -> dict[str, float | int]:
    """Число переключений и доля слов-вставок"""
    n = len(langs)
    foreign = sum(lang in FOREIGN for lang in langs)
    return {
        "n_switches": len(switch_points(langs)),
        "cs_ratio": foreign / n if n else 0.0,
        "n_foreign": foreign,
    }
