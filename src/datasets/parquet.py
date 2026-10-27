"""Parquet-датасет, который может отсутствовать"""

from __future__ import annotations

import logging

import pandas as pd
from kedro_datasets.pandas import ParquetDataset

logger = logging.getLogger(__name__)


class OptionalParquetDataset(ParquetDataset):
    """pandas.ParquetDataset; если файла нет — пустой DataFrame вместо ошибки

    Нужен для необязательных входов: например, синтез без реальных данных
    (промпты заданы вручную) или смесь без синтетики.
    """

    def load(self) -> pd.DataFrame:
        if not self._exists():
            logger.warning("%s не найден — возвращаю пустой DataFrame", self._filepath)
            return pd.DataFrame()
        return super().load()
