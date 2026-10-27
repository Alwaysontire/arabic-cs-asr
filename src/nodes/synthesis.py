"""Ноды синтеза: корпус -> CS-текст -> промпты -> TTS -> round-trip -> synth_dataset"""


from __future__ import annotations

import logging

import pandas as pd

from src.config.schemas import SynthesisConfig, TextConfig
from src.data.contract import annotate_text, to_contract
from src.synthesis.codeswitch import make_cs_text
from src.synthesis.corpus import load_corpus
from src.synthesis.prompts import select_prompts
from src.synthesis.roundtrip import roundtrip_score, roundtrip_stats
from src.synthesis.tts import synthesize_all

logger = logging.getLogger(__name__)


def load_corpus_node(synthesis: dict) -> pd.DataFrame:
    """
    Args:
        synthesis (dict): ``params:synthesis``; используются ``corpus``, ``min_words``,
            ``max_words``, ``max_sentences``, ``seed``.

    Returns:
        pd.DataFrame: ``text_corpus`` (``text_id, corpus, text, passthrough``).
    """
    cfg = SynthesisConfig(**synthesis)
    return load_corpus(
        cfg.enabled_corpus(),
        min_words=cfg.min_words,
        max_words=cfg.max_words,
        max_sentences=cfg.max_sentences,
        seed=cfg.seed,
    )


def make_cs_text_node(text_corpus: pd.DataFrame, synthesis: dict, text: dict) -> pd.DataFrame:
    """
    Returns:
        pd.DataFrame: ``cs_text`` — проверенный code-switched текст с диалектом и языком вставок.
    """
    cfg = SynthesisConfig(**synthesis)
    return make_cs_text(text_corpus, cfg.codeswitch, TextConfig(**text), cfg.seed)


def select_prompts_node(asr_dataset: pd.DataFrame, synthesis: dict) -> pd.DataFrame:
    """
    Args:
        asr_dataset (pd.DataFrame): Реальные данные (может быть пустым, если их ещё нет).

    Returns:
        pd.DataFrame: ``speaker_prompts`` (``name, wav, text, dialect, duration, origin``).
    """
    cfg = SynthesisConfig(**synthesis)
    return select_prompts(asr_dataset, cfg.tts.prompts, cfg.seed)


def synthesize_node(cs_text: pd.DataFrame, speaker_prompts: pd.DataFrame, synthesis: dict) -> pd.DataFrame:
    """
    Returns:
        pd.DataFrame: ``synth_raw`` — CS-текст + ``speaker, audio_path, duration, tts_ok``.
    """
    cfg = SynthesisConfig(**synthesis)
    return synthesize_all(cs_text, speaker_prompts, cfg.tts, cfg.seed)


def roundtrip_node(synth_raw: pd.DataFrame, synthesis: dict, text: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Returns:
        tuple: ``synth_scored`` — все строки с оценками судьи и причиной отбраковки;
            ``synth_dataset`` — прошедшие фильтр, в формате asr_dataset (``is_synthetic=True``);
            ``synth_stats`` — сводка отбраковки.
    """
    cfg, text_cfg = SynthesisConfig(**synthesis), TextConfig(**text)
    scored = roundtrip_score(synth_raw, cfg.roundtrip, text_cfg)
    stats = roundtrip_stats(scored)
    logger.info("Round-trip: оставлено %d из %d (%.1f ч), отбраковка: %s",
                stats["n_kept"], stats["n_total"], stats["hours_kept"], stats["reject_reasons"])

    kept = scored[scored["reject"].isna()]
    dataset = annotate_text(kept.rename(columns={"text": "raw_text"}), text_cfg).assign(
        utt_id=lambda d: "synth:" + d["text_id"] + ":" + d["speaker"].astype(str).str[-8:],
        source="synth",
        split="train",
        is_synthetic=True,
    )
    return scored.drop(columns=["text_norm"]), to_contract(dataset), stats
