"""Клиент TTS-сервера (scripts/tts_server.py): текст + голос-промпт -> wav 16 кГц

Повторный запуск дешёвый: имя файла — хеш (текст, промпт), готовые файлы не синтезируются заново.
"""

from __future__ import annotations

import base64
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

from src.common.hashing import sha256_of_text
from src.config.schemas import TTSConfig
from src.data.audio import decode_audio_bytes, duration_sec, write_wav

logger = logging.getLogger(__name__)

SYNTH_RAW_COLUMNS = ("text_id", "corpus", "text", "dialect", "foreign_lang", "speaker", "audio_path", "duration", "tts_ok")


def assign_prompts(cs_text: pd.DataFrame, prompts: pd.DataFrame, cfg: TTSConfig, seed: int) -> pd.Series:
    """Промпт на каждую строку: того же диалекта (если есть), равномерно по голосам"""

    rng = np.random.default_rng(seed)
    by_dialect = {d: g.index.to_numpy() for d, g in prompts.groupby(prompts["dialect"].fillna("unknown"))}
    picks = []
    for dialect in cs_text["dialect"].fillna("unknown"):
        pool = by_dialect.get(dialect) if cfg.assign == "dialect" else None
        picks.append(rng.choice(pool if pool is not None and len(pool) else prompts.index.to_numpy()))
    return pd.Series(picks, index=cs_text.index)


class TTSClient:
    def __init__(self, cfg: TTSConfig):
        self.cfg = cfg
        self._prompt_cache: dict[str, str] = {}

    def _prompt_b64(self, wav: str) -> str:
        if wav not in self._prompt_cache:
            self._prompt_cache[wav] = base64.b64encode(Path(wav).read_bytes()).decode("ascii")
        return self._prompt_cache[wav]

    def health(self) -> dict:
        r = requests.get(f"{self.cfg.endpoint.rstrip('/')}/health", timeout=10)
        r.raise_for_status()
        return r.json()

    def synthesize(self, text: str, prompt_wav: str, prompt_text: str) -> np.ndarray | None:
        payload = {
            "text": text,
            "prompt_text": prompt_text,
            "prompt_audio_b64": self._prompt_b64(prompt_wav),
            "language": self.cfg.language,
            "do_tn": self.cfg.do_tn,
        }
        for attempt in range(self.cfg.retries):
            try:
                r = requests.post(f"{self.cfg.endpoint.rstrip('/')}/synthesize", json=payload, timeout=self.cfg.timeout)
                if 400 <= r.status_code < 500:
                    # Ошибка запроса (пустой текст, неверный формат) — повтор не поможет
                    logger.warning("TTS отклонил запрос %d: %s", r.status_code, r.text[:200])
                    return None
                r.raise_for_status()
                return decode_audio_bytes(r.content, self.cfg.sample_rate)
            except requests.RequestException as e:
                logger.warning("TTS запрос не удался (попытка %d/%d): %s", attempt + 1, self.cfg.retries, e)
                time.sleep(2 ** attempt)
        return None


def synthesize_all(cs_text: pd.DataFrame, prompts: pd.DataFrame, cfg: TTSConfig, seed: int) -> pd.DataFrame:
    """Синтез всего CS-текста; строки с ошибкой синтеза остаются с ``tts_ok=False``"""

    client = TTSClient(cfg)
    try:
        logger.info("TTS-сервер: %s", client.health())
    except requests.RequestException as e:
        raise ConnectionError(f"TTS-сервер {cfg.endpoint} недоступен: {e}. Запустите scripts/tts_server.py") from e

    out_dir = Path(cfg.audio_dir)
    prompt_idx = assign_prompts(cs_text, prompts, cfg, seed)

    def run(i):
        row, prompt = cs_text.loc[i], prompts.loc[prompt_idx[i]]
        wav = out_dir / f"{sha256_of_text(row['text'] + '|' + prompt['name'])[:24]}.wav"
        if not wav.is_file():
            audio = client.synthesize(row["text"], prompt["wav"], prompt["text"])
            if audio is None or audio.size == 0:
                return prompt["name"], None, None
            write_wav(wav, audio, cfg.sample_rate)
        return prompt["name"], str(wav.resolve()), duration_sec(wav)

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
        results = list(tqdm(pool.map(run, cs_text.index), total=len(cs_text), desc="tts"))

    df = cs_text.copy()
    df["speaker"] = [r[0] for r in results]
    df["audio_path"] = [r[1] for r in results]
    df["duration"] = [r[2] for r in results]
    df["tts_ok"] = df["audio_path"].notna()
    logger.info("TTS: %d/%d успешно, %.1f ч", df["tts_ok"].sum(), len(df), df["duration"].fillna(0).sum() / 3600)
    return df[list(SYNTH_RAW_COLUMNS)]
