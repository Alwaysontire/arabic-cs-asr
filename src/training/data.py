"""Отбор реплик и запись переносимых выборок ASR в Arrow."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa

from src.common.hashing import sha256_of_file
from src.common.paths import atomic_write
from src.config.schemas import TextConfig
from src.data.frozen import iter_audio
from src.training.datasets import SPEECH_FIELDS


def select_rows(df: pd.DataFrame, split: str) -> pd.DataFrame:
    if split not in ("train", "val"):
        raise ValueError(f"Недоступная выборка для разработки: {split}")
    rows = df.loc[df["split"].eq(split)]
    keep = (
        rows["source_split"].eq("train" if split == "train" else "dev")
        & rows["label_provenance"].eq("human_reference")
        & rows["is_synthetic"].eq(False)
        & rows["text"].str.strip().str.len().gt(0)
        & rows["duration"].between(0, 30, inclusive="right")
    ).fillna(False)
    if split == "train":
        keep &= rows["sft_eligible"].eq(True).fillna(False)
    elif not keep.all():
        raise ValueError("Нельзя исключать реплики из val. Проверьте разметку и длину.")
    if not keep.any() or not rows.utt_id.is_unique:
        raise ValueError(f"{split}: выборка пуста или нарушена уникальность ID")
    return rows.loc[keep]


def benchmark_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Итоговая выборка переносится целиком, без фильтров конкретного эксперимента."""
    rows = df.loc[df["split"].eq("benchmark")]
    valid = (
        rows["source_split"].isin(["test", "external_benchmark"])
        & rows["label_provenance"].eq("human_reference")
        & rows["is_synthetic"].eq(False)
        & rows["sft_eligible"].eq(False)
        & rows["text"].str.strip().str.len().gt(0)
        & rows["duration"].between(0, 30, inclusive="right")
    )
    if rows.empty or not valid.fillna(False).all():
        raise ValueError("Нельзя исключать реплики из benchmark. Проверьте источник, разметку и длину.")
    return rows


def _write_split(rows: pd.DataFrame, path: Path) -> None:
    pending = rows[SPEECH_FIELDS].set_index("utt_id").to_dict("index")
    schema = pa.schema(
        [(k, pa.float64() if k == "duration" else pa.string()) for k in SPEECH_FIELDS]
        + [("pcm", pa.binary())]
    )
    with atomic_write(path) as file, pa.ipc.new_file(file, schema) as writer:
        batch = []
        for uid, audio in iter_audio(rows):
            record = pending.pop(uid)
            pcm = (audio * 32768).astype("<i2").tobytes()
            batch.append(dict(utt_id=uid, pcm=pcm, **record))
            if len(batch) == 64:
                writer.write_batch(pa.RecordBatch.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_batch(pa.RecordBatch.from_pylist(batch, schema=schema))
        if pending:
            raise ValueError(f"{path.name}: потеряно {len(pending)} реплик")


def prepare_baseline(df: pd.DataFrame, directory: Path, text: TextConfig) -> dict:
    info = {"text": text.model_dump()}
    splits = {name: select_rows(df, name) for name in ("train", "val")}
    splits["benchmark"] = benchmark_rows(df)
    for key in ("utt_id", "pcm16k_sha256"):
        if df[key].duplicated().any():
            raise ValueError(f"В выборках повторяется {key}")
    for split, rows in splits.items():
        path = directory / f"{split}.arrow"
        _write_split(rows, path)
        total = df.loc[df["split"] == split]
        info[split] = dict(
            n=len(rows),
            hours=rows.duration.sum() / 3600,
            sha256=sha256_of_file(path),
            excluded=len(total) - len(rows),
            excluded_hours=(total.duration.sum() - rows.duration.sum()) / 3600,
        )
    return info
