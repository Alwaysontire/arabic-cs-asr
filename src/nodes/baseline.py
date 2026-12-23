"""Упаковка корпуса для переноса на GPU-сервер."""

import logging
from pathlib import Path

import pandas as pd

from src.common.hashing import sha256_of_file
from src.config.schemas import BaselinePaths, DataConfig, TextConfig
from src.data.contract import annotate_text
from src.data.frozen import load_frozen
from src.training.data import prepare_baseline

logger = logging.getLogger(__name__)


def prepare_node(asr_dataset: pd.DataFrame, data: dict, text: dict, paths: dict) -> dict:
    root = DataConfig(**data).frozen_dir
    if not root:
        raise ValueError("Для бейзлайна нужен замороженный снимок")
    data_dir = Path(BaselinePaths(**paths).data_dir)
    text_cfg = TextConfig(**text)
    raw = load_frozen(Path(root))
    # Сверяем источник и координаты с манифестами, чтобы не упаковать устаревший Parquet.
    expected = annotate_text(raw, text_cfg).assign(is_synthetic=False)
    expected["sft_eligible"] = expected.split.eq("train") & expected.text.ne("")
    pd.testing.assert_frame_equal(
        asr_dataset[expected.columns].reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    info = prepare_baseline(asr_dataset, data_dir, text_cfg)
    info["benchmark"]["snapshot"] = Path(root).name
    info["benchmark"]["manifest_sha256"] = sha256_of_file(Path(root) / "benchmark.jsonl")
    for split in ("train", "val", "benchmark"):
        logger.info("Подготовлен %s: %s", split, info[split])
    return info
