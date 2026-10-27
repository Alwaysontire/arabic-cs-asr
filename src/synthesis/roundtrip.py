"""Round-trip контроль синтеза: распознаём аудио сильной ASR-моделью и сравниваем с текстом

Причины отбраковки (колонка ``reject``):
  tts_failed — сервер не вернул аудио;
  too_long   — длиннее окна судьи;
  speed      — символов в секунду вне [min, max] (тишина, «зажёванная» речь, обрыв);
  len_ratio  — у судьи заметно больше / меньше слов, чем в тексте (повторы, обрывы);
  cer_matrix — judge_scope=matrix: арабская часть не совпала (пропуски, мусор);
  cer / wer  — judge_scope=full: не совпал весь текст, включая вставки;
  cs_recall  — judge_scope=full и задан порог: вставки en/fr не распознаны.

По умолчанию (matrix) вставки судьёй не проверяются: Whisper сам плохо распознаёт
code-switching и браковал бы именно нужные нам примеры. cs_recall всё равно
считается и попадает в отчёт — как диагностика.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.config.schemas import RoundTripConfig, TextConfig
from src.data.audio import load_audio
from src.evaluation.metrics import rates, score_pair
from src.text.markup import clean_decoded
from src.text.normalize import normalize_text

logger = logging.getLogger(__name__)

SCORE_COLUMNS = ("cer_matrix", "len_ratio", "cer", "wer", "cs_recall")


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class WhisperJudge:
    """Whisper без форсирования языка (по умолчанию): иначе вставки транслитерируются в арабицу"""

    def __init__(self, cfg: RoundTripConfig):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(cfg.judge_model)
        self.model = WhisperForConditionalGeneration.from_pretrained(cfg.judge_model).to(self.device, self.dtype).eval()

    @torch.no_grad()
    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        feats = self.processor.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features
        out = self.model.generate(
            input_features=feats.to(self.device, self.dtype),
            language=self.cfg.judge_language,
            task="transcribe",
            num_beams=self.cfg.num_beams,
        )
        seqs = out.sequences if hasattr(out, "sequences") else out
        return [clean_decoded(t, []) for t in self.processor.tokenizer.batch_decode(seqs, skip_special_tokens=False)]


def _reject_reason(m: dict, cfg: RoundTripConfig) -> str | None:
    if m["len_ratio"] is not None and not cfg.min_len_ratio <= m["len_ratio"] <= cfg.max_len_ratio:
        return "len_ratio"
    if cfg.judge_scope == "matrix":
        if m["cer_matrix"] is not None and m["cer_matrix"] > cfg.max_cer:
            return "cer_matrix"
        return None
    if m["cer"] is not None and m["cer"] > cfg.max_cer:
        return "cer"
    if m["wer"] is not None and m["wer"] > cfg.max_wer:
        return "wer"
    if cfg.min_cs_recall is not None and m["cs_recall"] is not None and m["cs_recall"] < cfg.min_cs_recall:
        return "cs_recall"
    return None


def roundtrip_score(synth_raw: pd.DataFrame, cfg: RoundTripConfig, text_cfg: TextConfig) -> pd.DataFrame:
    """Добавить ``judge_text, chars_per_sec, reject`` и метрики :data:`SCORE_COLUMNS` к синтезу"""

    df = synth_raw.copy()
    df["text_norm"] = [normalize_text(t, text_cfg.normalize) for t in df["text"]]
    df["chars_per_sec"] = df["text_norm"].str.len() / df["duration"].where(df["duration"] > 0)
    df["reject"] = None
    df.loc[~df["tts_ok"], "reject"] = "tts_failed"
    df.loc[df["reject"].isna() & (df["duration"] > cfg.max_duration), "reject"] = "too_long"
    speed_ok = df["chars_per_sec"].between(cfg.min_chars_per_sec, cfg.max_chars_per_sec)
    df.loc[df["reject"].isna() & ~speed_ok, "reject"] = "speed"
    for col in ("judge_text", *SCORE_COLUMNS):
        df[col] = None

    todo = df.index[df["reject"].isna()]
    if not cfg.enabled or todo.empty:
        return df

    judge = WhisperJudge(cfg)
    for start in tqdm(range(0, len(todo), cfg.batch_size), desc="roundtrip"):
        idx = todo[start:start + cfg.batch_size]
        hyps = judge.transcribe([load_audio(p) for p in df.loc[idx, "audio_path"]])
        for i, hyp in zip(idx, hyps):
            hyp_norm = normalize_text(hyp, text_cfg.normalize)
            m = rates(score_pair(df.at[i, "text_norm"], hyp_norm, langid=text_cfg.langid))
            df.at[i, "judge_text"] = hyp_norm
            for col in SCORE_COLUMNS:
                df.at[i, col] = m[col]
            df.at[i, "reject"] = _reject_reason(m, cfg)
    return df


def roundtrip_stats(scored: pd.DataFrame) -> dict:
    kept = scored[scored["reject"].isna()]
    num = lambda s: None if s.dropna().empty else float(s.dropna().astype(float).median())  # noqa: E731
    return {
        "n_total": int(len(scored)),
        "n_kept": int(len(kept)),
        "kept_share": float(len(kept) / len(scored)) if len(scored) else 0.0,
        "hours_kept": float(kept["duration"].sum() / 3600),
        "reject_reasons": scored["reject"].value_counts().to_dict(),
        "median": {**{col: num(scored[col]) for col in SCORE_COLUMNS}, "chars_per_sec": num(scored["chars_per_sec"])},
        "kept_by_dialect": kept["dialect"].fillna("unknown").value_counts().to_dict(),
        "kept_by_foreign_lang": kept["foreign_lang"].fillna("unknown").value_counts().to_dict(),
        "kept_by_speaker": int(kept["speaker"].nunique()),
    }
