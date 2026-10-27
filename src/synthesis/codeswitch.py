"""Генерация code-switched текста: LLM переписывает предложение в арабский диалект со вставками en/fr

LLM — любая OpenAI-совместимая (vLLM / SGLang с Qwen, или облачный API).
Результат проверяется пословной разметкой языков: есть ли вставки и не слишком ли их много.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

from src.config.schemas import CodeSwitchGenConfig, TextConfig
from src.text.langid import FOREIGN, cs_stats, tag_words
from src.text.normalize import normalize_text

logger = logging.getLogger(__name__)

CS_TEXT_COLUMNS = ("text_id", "corpus", "source_text", "text", "dialect", "foreign_lang", "n_switches", "cs_ratio")

_LANG_NAMES = {"en": "English", "fr": "French"}

SYSTEM_PROMPT = (
    "You write realistic transcripts of spoken Arabic as used by bilingual speakers. "
    "Output only the transcript: no quotes, no explanations, no transliteration, no translation."
)

USER_PROMPT = """Rewrite the text below as one natural spoken utterance in {dialect} Arabic, \
in the setting: {domain}.
Speakers code-switch: insert {foreign} words or short phrases where a real {dialect} speaker would \
(technical terms, product names, fillers, set phrases). Keep {foreign} words in Latin script, \
everything else in Arabic script. Roughly {pct}% of the words should be {foreign}. \
Keep the meaning, do not add new content, no emojis, no markdown.

Text: {text}"""


def _post_chat(cfg: CodeSwitchGenConfig, messages: list[dict]) -> str | None:
    headers = {}
    if key := os.environ.get(cfg.api_key_env):
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": cfg.model, "messages": messages, "temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
    for attempt in range(cfg.retries):
        try:
            r = requests.post(f"{cfg.endpoint.rstrip('/')}/chat/completions", json=payload, headers=headers, timeout=cfg.timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except (requests.RequestException, KeyError, ValueError) as e:
            logger.warning("LLM запрос не удался (попытка %d/%d): %s", attempt + 1, cfg.retries, e)
            time.sleep(2 ** attempt)
    return None


def _pick_foreign(cfg: CodeSwitchGenConfig, dialect: str, rng: np.random.Generator) -> str:
    weights = cfg.dialect_foreign_override.get(dialect, cfg.foreign_langs)
    langs = list(weights)
    p = np.array([weights[lang] for lang in langs], dtype=float)
    return str(rng.choice(langs, p=p / p.sum()))


def _validate(text: str, text_cfg: TextConfig, cfg: CodeSwitchGenConfig) -> dict | None:
    """Пословная разметка нормализованного текста; None — если CS нет или вставок слишком много"""
    words = normalize_text(text, text_cfg.normalize).split()
    langs = tag_words(words, text_cfg.langid)
    stats = cs_stats(langs)
    if "ar" not in langs or stats["n_switches"] == 0:
        return None
    if not cfg.min_cs_ratio <= stats["cs_ratio"] <= cfg.max_cs_ratio:
        return None
    foreign = [lang for lang in langs if lang in FOREIGN]
    return {**stats, "foreign_lang": max(set(foreign), key=foreign.count)}


def make_cs_text(corpus: pd.DataFrame, cfg: CodeSwitchGenConfig, text_cfg: TextConfig, seed: int) -> pd.DataFrame:
    """Переписать корпус в CS-речь; passthrough-строки только проверяются"""

    rng = np.random.default_rng(seed)
    jobs = []
    for row in corpus.itertuples(index=False):
        if row.passthrough:
            jobs.append((row, None, None, None))
            continue
        dialect = str(rng.choice(cfg.dialects))
        foreign = _pick_foreign(cfg, dialect, rng)
        pct = int(rng.integers(10, 35))
        prompt = USER_PROMPT.format(dialect=dialect, domain=cfg.domain, foreign=_LANG_NAMES[foreign], pct=pct, text=row.text)
        jobs.append((row, dialect, foreign, prompt))

    llm_jobs = [j for j in jobs if j[3] is not None]
    if llm_jobs and not cfg.enabled:
        raise ValueError(
            f"{len(llm_jobs)} предложений требуют LLM-переписывания, а synthesis.codeswitch.enabled=false; "
            "включите его или пометьте корпус passthrough: true"
        )

    def run(job):
        row, _, _, prompt = job
        if prompt is None:
            return row.text
        return _post_chat(cfg, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
        outputs = list(tqdm(pool.map(run, jobs), total=len(jobs), desc="codeswitch"))

    rows, n_failed, n_rejected = [], 0, 0
    for (row, dialect, _, _), text in zip(jobs, outputs):
        if not text:
            n_failed += 1
            continue
        text = " ".join(text.split())
        stats = _validate(text, text_cfg, cfg)
        if stats is None:
            n_rejected += 1
            continue
        rows.append({"text_id": row.text_id, "corpus": row.corpus, "source_text": row.text, "text": text,
                     "dialect": dialect, **stats})

    logger.info("CS-текст: %d готово, %d ошибок LLM, %d не прошли проверку CS", len(rows), n_failed, n_rejected)
    return pd.DataFrame(rows, columns=list(CS_TEXT_COLUMNS))
