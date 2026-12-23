"""Чтение / запись аудио: моно float32, 16 кГц"""

from __future__ import annotations

import hashlib
import io
import json
import math
from functools import cache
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
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except sf.LibsndfileError:
        return decode_audio_bytes(Path(path).read_bytes(), target_sr)
    return to_mono_16k(audio, sr, target_sr)


def read_audio_bytes(data: bytes) -> tuple[np.ndarray, int]:
    """Декодировать клип на исходной частоте, включая WebM и MP4 из TunSwitch."""
    try:
        return sf.read(io.BytesIO(data), dtype="float32")
    except sf.LibsndfileError:
        import av

        with av.open(io.BytesIO(data)) as container:
            stream = container.streams.audio[0]
            sr = stream.rate
            converter = av.AudioResampler(format="flt", layout="mono", rate=sr)
            chunks = [
                out.to_ndarray().ravel()
                for frame in container.decode(stream)
                for out in converter.resample(frame)
            ]
            chunks.extend(out.to_ndarray().ravel() for out in converter.resample(None))
            return np.concatenate(chunks), sr


def decode_audio_bytes(data: bytes, target_sr: int = TARGET_SR) -> np.ndarray:
    audio, sr = read_audio_bytes(data)
    return to_mono_16k(audio, sr, target_sr)


@cache
def _v1_pcm_deltas() -> dict[str, list[list[int]]]:
    """SHA-256 результата декодера → пары (индекс отсчёта, поправка на ±1 PCM16)."""
    return json.loads(Path(__file__).with_name("v1_pcm_deltas.json").read_text(encoding="utf-8"))


def pcm16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Моно PCM16 с тем же полифазным ресемплингом и округлением, что в снимке v1."""
    from scipy.signal import resample_poly

    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != TARGET_SR:
        gcd = math.gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // gcd, sr // gcd)
    if not mono.size or not np.isfinite(mono).all():
        raise ValueError("Пустой клип или нечисловые отсчёты")
    return np.rint(np.clip(mono * 32768, -32768, 32767)).astype("<i2")


def checked_pcm16k(audio: np.ndarray, sr: int, expected: str) -> np.ndarray:
    """Проверить отпечаток PCM16 из снимка v1 и вернуть float32 для обучения."""
    pcm = pcm16k(audio, sr)
    digest = hashlib.sha256(pcm.tobytes()).hexdigest()
    if digest != expected:
        # У 182 WebM из TunSwitchTO смена libavcodec изменила округление 211 отсчётов.
        # Поправки применимы только к точно известному выходу декодера.
        for index, delta in _v1_pcm_deltas().get(digest, ()):
            pcm[index] += delta
        digest = hashlib.sha256(pcm.tobytes()).hexdigest()
    if digest != expected:
        raise ValueError("Несовпадение pcm16k_sha256")
    return pcm.astype(np.float32) / 32768


def write_wav(path: str | Path, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    """Атомарно записать 16-bit PCM wav"""
    with atomic_write(Path(path), mode="wb") as f:
        sf.write(f, audio, sr, format="WAV", subtype="PCM_16")


def duration_sec(path: str | Path) -> float:
    """Длительность по заголовку или декодированием для неподдерживаемых контейнеров."""
    try:
        return float(sf.info(str(path)).duration)
    except sf.LibsndfileError:
        audio, sr = read_audio_bytes(Path(path).read_bytes())
        return len(audio) / sr
