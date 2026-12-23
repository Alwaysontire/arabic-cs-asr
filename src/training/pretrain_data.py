"""Локальные записи без транскрипций для предварительного обучения энкодера."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict

from src.common.hashing import sha256_of_file
from src.data.audio import TARGET_SR, pcm16k

_MIN_SAMPLES = 320  # Два кадра Whisper по 10 мс для маски и контекста.


class _Recording(BaseModel):
    model_config = ConfigDict(strict=True, str_strip_whitespace=True, str_min_length=1, hide_input_in_errors=True)

    utt_id: str
    audio_filepath: str
    group: str
    split: Literal["train", "val"]
    source_split: Literal["train", "dev", "val", "validation", "unlabeled"] | None = None


def _holdouts(root: Path | None):
    ids, groups, paths, hashes = set(), set(), set(), set()
    if root is not None:
        sums = root / "SHA256SUMS"
        checksums = {}
        if sums.is_file():
            for line in sums.read_text(encoding="utf-8").splitlines():
                digest, name = line.split(maxsplit=1)
                checksums[name] = digest
        for split in ("val", "benchmark"):
            manifest = root / f"{split}.jsonl"
            if sums.is_file() and sha256_of_file(manifest) != checksums.get(manifest.name):
                raise ValueError(f"{manifest} не совпадает с SHA256SUMS")
            with manifest.open(encoding="utf-8") as lines:
                for line in lines:
                    row = json.loads(line)
                    ids.add(row["id"])
                    groups.add(row["group"])
                    hashes.add(row["pcm16k_sha256"])
                    # В v1 пути заданы от корня проекта, включая исходные клипы из Parquet.
                    for name in (row["audio_path"], row.get("original_audio_path")):
                        if name:
                            paths.add(Path(name).resolve())
    return ids, groups, paths, hashes


class AudioChunks:
    def __init__(self, manifest, max_samples, heldout_hashes):
        self.manifest = manifest
        self.max_samples = max_samples
        self.heldout_hashes = heldout_hashes
        self.chunks = []
        self.info = {"recordings": 0, "n": 0, "hours": 0.0}

    def add(self, path, uid, line):
        metadata = sf.info(path)
        if metadata.format not in {"WAV", "WAVEX", "FLAC"}:
            raise ValueError("Ожидается локальная запись WAV или FLAC")
        frames, sr = metadata.frames, metadata.samplerate
        limit = self.max_samples * sr // TARGET_SR
        # Равномерная нарезка сохраняет короткий хвост без перекрытий и потерь.
        n = max(1, math.ceil(frames / max(1, limit)))
        if (frames // n) * TARGET_SR < _MIN_SAMPLES * sr:
            raise ValueError("Слишком короткий фрагмент для Whisper, требуется минимум 20 мс")
        for i in range(n):
            start, end = i * frames // n, (i + 1) * frames // n
            self.chunks.append((path, uid, start, end, line))
        self.info["n"] += n
        self.info["recordings"] += 1
        self.info["hours"] += frames / sr / 3600

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        path, uid, start, end, line = self.chunks[index]
        try:
            with sf.SoundFile(path) as file:
                file.seek(start)
                raw = file.read(end - start, dtype="float32")
                pcm = pcm16k(raw, file.samplerate)
            if len(raw) != end - start or not _MIN_SAMPLES <= len(pcm) <= self.max_samples:
                raise ValueError("Некорректная длина аудиофрагмента")
            digest = hashlib.sha256(pcm).hexdigest()
            if digest in self.heldout_hashes:
                raise ValueError("Совпадение PCM с отложенной записью val или benchmark")
        except (RuntimeError, ValueError, OSError) as exc:
            raise ValueError(f"{self.manifest}:{line} ({uid}): {exc}") from exc
        return {
            "utt_id": uid, "start_frame": start, "pcm16k_sha256": digest,
            "audio": pcm.astype(np.float32) / 32768,
        }

    def exclude_validation(self, val):
        # Храним только отпечатки val. Копии с другим именем отсеиваются до шага оптимизатора.
        self.heldout_hashes = self.heldout_hashes.union(row["pcm16k_sha256"] for row in val)


def load_audio_splits(manifest: Path, frozen_dir: Path | None, max_samples: int) -> dict[str, AudioChunks]:
    ids, groups, paths, hashes = _holdouts(frozen_dir)
    splits = {name: AudioChunks(manifest, max_samples, hashes) for name in ("train", "val")}
    owners, files = {}, set()
    with manifest.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            try:
                row = _Recording.model_validate_json(line)
                if row.split == "train" and row.source_split in {"dev", "val", "validation"}:
                    raise ValueError("В train попала авторская валидация")
                path = (manifest.parent / row.audio_filepath).resolve()
                if row.utt_id in ids or row.group in groups or path in paths:
                    raise ValueError("Повтор utt_id или пересечение с val/benchmark v1")
                if owners.setdefault(row.group, row.split) != row.split:
                    raise ValueError("Одна group в train и val")
                stat = path.stat()
                key = (stat.st_dev, stat.st_ino)
                if key in files:
                    raise ValueError("Один файл указан несколько раз")
                ids.add(row.utt_id)
                files.add(key)
                splits[row.split].add(path, row.utt_id, number)
            except (RuntimeError, ValueError, OSError) as exc:
                raise ValueError(f"{manifest}:{number}: {exc}") from exc
    for split, dataset in splits.items():
        if not len(dataset):
            raise ValueError(f"{manifest}: пустой сплит {split}")
    return splits
