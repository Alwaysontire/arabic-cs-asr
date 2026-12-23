"""Загрузка неизменяемых выборок v1. Пути к аудио считаются от корня проекта."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.common.hashing import sha256_of_file, sha256_of_text
from src.data.audio import checked_pcm16k, read_audio_bytes

_SPLITS = {"train": {"train"}, "val": {"dev"}, "benchmark": {"test", "external_benchmark"}}
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Seconds = Annotated[float, Field(ge=0)]


class FrozenUtterance(BaseModel):
    """Формат одной исходной строки до нормализации и разметки."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_min_length=1)

    id: str
    source: str
    split: Literal["train", "val", "benchmark"]
    source_split: str
    label_provenance: Literal["human_reference"]
    group: str
    dedup_group: str
    duration_s: float = Field(gt=0)
    text: str
    text_mixed_script: bool
    ref_sha256: Digest
    pcm16k_sha256: Digest
    audio_path: str
    start_s: Seconds | None = None
    end_s: Seconds | None = None
    parquet_row: int | None = Field(default=None, ge=0)
    audio_column: str | None = None
    recording_start_s: Seconds | None = None
    recording_end_s: Seconds | None = None
    speaker: str | None = None
    language_pair: str | None = None
    original_audio_path: str | None = None

    @model_validator(mode="after")
    def check_reference(self) -> FrozenUtterance:
        if self.source_split not in _SPLITS[self.split]:
            raise ValueError(f"{self.source_split} недопустим для {self.split}")
        if sha256_of_text(self.text) != self.ref_sha256:
            raise ValueError("Несовпадение ref_sha256")
        if self.parquet_row is not None:
            if not self.audio_column or self.start_s is not None or self.end_s is not None:
                raise ValueError("Для Parquet нужен audio_column без повторной нарезки")
        elif (
            self.audio_column is not None
            or self.start_s is None
            or self.end_s is None
            or self.end_s <= self.start_s
        ):
            raise ValueError("Ожидается интервал start_s < end_s")
        start, end = self.recording_start_s, self.recording_end_s
        if (start is None) != (end is None) or (start is not None and end is not None and end <= start):
            raise ValueError("Неверный интервал исходной записи")
        return self


def load_frozen(root: Path) -> pd.DataFrame:
    checksums = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name] = digest

    rows = []
    for split in _SPLITS:
        path = root / f"{split}.jsonl"
        if sha256_of_file(path) != checksums.get(path.name):
            raise ValueError(f"{path}: манифест не совпадает с SHA256SUMS")
        with path.open(encoding="utf-8") as lines:
            for n, line in enumerate(lines, 1):
                try:
                    row = FrozenUtterance.model_validate_json(line)
                    if row.split != split:
                        raise ValueError(f"Внутри {split} обнаружен {row.split}")
                except ValueError as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc
                rows.append(row.model_dump())

    df = pd.DataFrame(rows).rename(columns={"id": "utt_id", "text": "raw_text", "duration_s": "duration"})
    if df.empty or set(df["split"]) != set(_SPLITS):
        raise ValueError("Пустая выборка в снимке")
    for key in ("utt_id", "pcm16k_sha256", "dedup_group"):
        repeated = df[key].duplicated()
        if repeated.any():
            raise ValueError(f"Дубликат {key}: {df.loc[repeated, key].iloc[0]}")
    if df.groupby("group")["split"].nunique().gt(1).any():
        raise ValueError("Одна group попала в разные выборки")
    df["parquet_row"] = df["parquet_row"].astype("Int64")
    df["dialect"] = df["source"].map(
        {
            "ArzEn": "egyptian",
            "TunSwitchCS": "maghrebi",
            "TunSwitchTO": "maghrebi",
            "TEDxTN": "maghrebi",
            "SCC": "gulf",
        }
    )
    for prefix, dialect in (("Egyptian", "egyptian"), ("Saudi", "gulf")):
        df.loc[df["language_pair"].str.startswith(prefix, na=False), "dialect"] = dialect
    return df


def _packed_clips(path: Path, column: str, rows: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    # Номер строки абсолютный, включая все предыдущие группы строк.
    pending = {int(r.parquet_row): r for r in rows.itertuples(index=False)}
    if len(pending) != len(rows):
        raise ValueError(f"{path}: повторный parquet_row")
    offset = 0
    with pq.ParquetFile(path) as file:
        for i in range(file.num_row_groups):
            stop = offset + file.metadata.row_group(i).num_rows
            if any(offset <= k < stop for k in pending):
                for batch in file.iter_batches(batch_size=64, columns=[column], row_groups=[i]):
                    for j in range(len(batch)):
                        row = pending.pop(offset + j, None)
                        if row is None:
                            continue
                        try:
                            data = batch.column(0)[j].as_py()["bytes"]
                            audio, sr = read_audio_bytes(data)
                            clip = checked_pcm16k(audio, sr, row.pcm16k_sha256)
                        except Exception as exc:
                            raise ValueError(f"{path}:{offset + j} ({row.utt_id}): {exc}") from exc
                        yield row.utt_id, clip
                    offset += len(batch)
                    if not pending:
                        return
            offset = stop
    raise ValueError(f"{path}: отсутствует parquet_row {min(pending)}")


def iter_audio(df: pd.DataFrame) -> Iterator[tuple[str, np.ndarray]]:
    """Выдать (utt_id, mono float32 16 кГц) по файлам, порядок строк может отличаться."""
    for name, rows in df.groupby("audio_path", sort=False):
        path = Path(name)
        packed = rows["parquet_row"].notna()
        for column, clips in rows[packed].groupby("audio_column"):
            yield from _packed_clips(path, column, clips)
        if packed.all():
            continue
        with sf.SoundFile(path) as file:
            sr = file.samplerate
            for row in rows[~packed].itertuples(index=False):
                start, end = round(row.start_s * sr), round(row.end_s * sr)
                if end > len(file) or start >= end:
                    raise ValueError(f"{row.utt_id}: интервал выходит за границы {path}")
                file.seek(start)
                audio = file.read(end - start, dtype="float32")
                try:
                    yield row.utt_id, checked_pcm16k(audio, sr, row.pcm16k_sha256)
                except ValueError as exc:
                    raise ValueError(f"{path} ({row.utt_id}): {exc}") from exc
