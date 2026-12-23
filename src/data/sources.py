"""Чтение манифестов и наборов Hugging Face до нормализации текста."""

from __future__ import annotations

import json
import logging
from hashlib import sha256
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from src.common.hashing import sha256_of_file, sha256_of_text
from src.config.schemas import DataSourceConfig
from src.data.audio import decode_audio_bytes, duration_sec, load_audio, write_wav

logger = logging.getLogger(__name__)

RAW_COLUMNS = (
    "utt_id",
    "source",
    "split",
    "audio_path",
    "duration",
    "raw_text",
    "dialect",
    "speaker",
    "translation",
)
_MANIFEST_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv", ".parquet"}


def _read_manifest(path: Path) -> pd.DataFrame:
    if path.suffix == ".json":
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass  # В старых манифестах .json встречается по одному объекту на строку.
        else:
            return pd.DataFrame([records] if isinstance(records, dict) else records)
    if path.suffix in (".jsonl", ".json"):
        with path.open(encoding="utf-8") as f:
            return pd.DataFrame([json.loads(line) for line in f if line.strip()])
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")


def _manifest_files(source: DataSourceConfig) -> dict[str, list[Path]]:
    if source.path is None:
        raise ValueError(f"Не задан data.sources.{source.name}.path в conf/base/source.yml")
    root = Path(source.path).expanduser()
    if root.is_file():
        if len(source.splits) != 1:
            raise ValueError(f"{source.name}: path — один файл, значит сплит должен быть один")
        return {next(iter(source.splits)): [root]}
    files: dict[str, list[Path]] = {}
    for split, pattern in source.splits.items():
        matched = [p for p in sorted(root.glob(pattern)) if p.suffix in _MANIFEST_SUFFIXES]
        if not matched:
            raise FileNotFoundError(f"{source.name}: для сплита {split!r} нет манифестов по {root / pattern}")
        files[split] = matched
    return files


def _canon(raw: pd.DataFrame, source: DataSourceConfig, origin: str) -> pd.DataFrame:
    missing = set(source.column_map.values()) - set(raw.columns)
    if missing:
        raise KeyError(f"{origin}: нет колонок {sorted(missing)}, есть: {list(raw.columns)}")
    return pd.DataFrame({canon: raw[col].values for canon, col in source.column_map.items()})


def _load_manifest_source(source: DataSourceConfig) -> pd.DataFrame:
    frames = []
    for split, paths in _manifest_files(source).items():
        for path in paths:
            df = _canon(_read_manifest(path), source, str(path))
            df["audio_path"] = [
                str(p if Path(p).is_absolute() else (path.parent / p).resolve()) for p in df.pop("audio")
            ]
            df["split"] = split
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _cache_audio(audio: dict, directory: Path) -> Path:
    # Порядок строк HF может измениться между ревизиями одного источника.
    data = audio.get("bytes")
    digest = sha256(data).hexdigest() if data else sha256_of_file(Path(audio["path"]))
    wav = directory / f"{digest}.wav"
    if not wav.is_file():
        samples = decode_audio_bytes(data) if data else load_audio(audio["path"])
        write_wav(wav, samples)
    return wav


def _load_hf_source(source: DataSourceConfig, audio_dir: Path) -> pd.DataFrame:
    """Скачать сплиты HF и материализовать аудио в wav (повторный запуск файлы не перезаписывает)"""
    from datasets import Audio, load_dataset

    if source.path is None:
        raise ValueError(f"Не задан data.sources.{source.name}.path (id датасета HF)")
    audio_col = source.column_map["audio"]
    out_dir = audio_dir / source.name
    frames = []
    for split, hf_split in source.splits.items():
        ds = load_dataset(source.path, source.hf_config, split=hf_split)
        # decode=False: байты/путь как есть, декодируем сами — не зависим от бэкенда datasets
        ds = ds.cast_column(audio_col, Audio(decode=False))
        rows = []
        for item in tqdm(ds, desc=f"{source.name}/{split}"):
            wav = _cache_audio(item[audio_col], out_dir)
            row = {canon: item[col] for canon, col in source.column_map.items() if canon != "audio"}
            row["audio_path"] = str(wav.resolve())
            rows.append(row)
        df = pd.DataFrame(rows)
        df["split"] = split
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_source(source: DataSourceConfig, audio_dir: Path) -> pd.DataFrame:
    """Прочитать источник и привести к :data:`RAW_COLUMNS`"""

    df = _load_manifest_source(source) if source.kind == "manifest" else _load_hf_source(source, audio_dir)
    df["source"] = source.name
    df["raw_text"] = df.pop("text").fillna("").astype(str)
    if "dialect" not in df:
        df["dialect"] = source.dialect
    for col in ("speaker", "translation", "duration"):
        if col not in df:
            df[col] = None
    if df["duration"].isna().any():
        missing = df["duration"].isna()
        df.loc[missing, "duration"] = [duration_sec(p) for p in df.loc[missing, "audio_path"]]
    df["duration"] = df["duration"].astype(float)
    df["utt_id"] = [f"{source.name}:{sha256_of_text(p)[:16]}" for p in df["audio_path"]]

    logger.info("%s: %d записей, %.1f ч", source.name, len(df), df["duration"].sum() / 3600)
    return df[list(RAW_COLUMNS)]
