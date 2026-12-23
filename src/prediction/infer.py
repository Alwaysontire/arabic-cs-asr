"""Распознавание для валидации, итоговой оценки и zero-shot."""

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common.paths import atomic_write
from src.text.normalize import normalize_text
from src.training.model import precision


@torch.inference_mode()
def predict(asr, dataset, batch_size: int, *, split: str = "val") -> pd.DataFrame:
    model = asr.model
    model.eval()
    records = []
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=asr.collator.inference_batch)
    for inputs, rows in tqdm(loader, desc=split):
        with precision(model.device):
            outputs = asr.transcribe(inputs.to(model.device))
        for row, decoded in zip(rows, outputs, strict=True):
            records.append(
                dict(
                    utt_id=row["utt_id"],
                    source=row["source"],
                    reference=row["text"],
                    langs=row["langs"],
                    decoded=decoded,
                )
            )
    return pd.DataFrame(records)


def save_predictions(predictions, text, path):
    with atomic_write(path, mode="w", encoding="utf-8") as file:
        predictions.assign(
            hypothesis=[normalize_text(s, text.normalize) for s in predictions.decoded]
        ).to_json(
            file,
            orient="records",
            lines=True,
            force_ascii=False,
        )
