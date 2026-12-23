"""Произвольный доступ к репликам из переносимого кэша Arrow."""

from pathlib import Path

import numpy as np
import pyarrow as pa

from src.common.hashing import sha256_of_file
from src.common.io import read_json
from src.config.schemas import TextConfig

SPEECH_FIELDS = ["utt_id", "source", "text", "langs", "duration", "pcm16k_sha256"]


class SpeechDataset:
    def __init__(self, directory: Path, split: str, text: TextConfig, info: dict | None = None):
        if split not in ("train", "val", "benchmark"):
            raise ValueError(split)
        if info is None:
            info = read_json(directory / "info.json")
        path = directory / f"{split}.arrow"
        if split not in info or not path.is_file():
            raise ValueError(f"Нет данных {split} в {directory}. Запустите kedro run --pipeline=prepare_baseline.")
        self.info = info[split]
        if info["text"] != text.model_dump() or sha256_of_file(path) != self.info["sha256"]:
            raise ValueError(
                f"Изменилась конфигурация текста или файл {path}. Пересоберите prepare_baseline."
            )
        self.table = pa.ipc.open_file(pa.memory_map(str(path))).read_all()
        if len(self.table) != self.info["n"]:
            raise ValueError(f"Число записей {split} в Arrow и info.json не совпадает")

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = {key: self.table[key][index].as_py() for key in SPEECH_FIELDS}
        pcm = self.table["pcm"][index].as_buffer()
        row["audio"] = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        return row
