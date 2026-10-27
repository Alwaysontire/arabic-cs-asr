"""Чтение / запись аудио: моно float32, 16 кГц"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from src.common.paths import atomic_write

TARGET_SR = 16000


def to_mono_16k(audio: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Свести каналы и передискретизировать"""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    if sr != target_sr:
        import soxr
        audio = soxr.resample(audio, sr, target_sr, quality="HQ").astype(np.float32, copy=False)
    return audio


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(audio, sr, target_sr)


def decode_audio_bytes(data: bytes, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return to_mono_16k(audio, sr, target_sr)


def write_wav(path: str | Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    """Атомарно записать 16-bit PCM wav"""
    with atomic_write(Path(path), mode="wb") as f:
        sf.write(f, audio, sr, format="WAV", subtype="PCM_16")


def duration_sec(path: str | Path) -> float:
    """Длительность по заголовку файла (без чтения сэмплов)"""
    return float(sf.info(str(path)).duration)
