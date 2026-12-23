"""Батчи ASR для обучения и распознавания без подсказки из эталона."""

from itertools import pairwise

import pyarrow.compute as pc
import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.audio import TARGET_SR


class AudioCollator:
    def __init__(self, processor):
        self.processor = processor

    def inference_batch(self, rows):
        return self._audio(rows), rows


class WhisperCollator(AudioCollator):
    def validate_targets(self, dataset, max_positions: int) -> None:
        # Проверяем весь train до первого шага, не читая аудио.
        ids = self.processor.tokenizer(dataset.table["text"].to_pylist(), truncation=False).input_ids
        for i, seq in enumerate(ids):
            if len(seq) - 1 > max_positions:
                raise ValueError(f"Слишком длинная цель Whisper: {dataset.table['utt_id'][i].as_py()}")

    def _audio(self, rows):
        return self.processor.feature_extractor(
            [row["audio"] for row in rows],
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            return_attention_mask=True,
            padding="max_length",
            truncation=False,
        )

    def training_batch(self, rows):
        ids = self.processor.tokenizer([row["text"] for row in rows], add_special_tokens=True).input_ids
        # Whisper добавляет стартовый токен при сдвиге. EOS остаётся целью даже при pad == eos.
        labels = pad_sequence([torch.tensor(seq[1:]) for seq in ids], batch_first=True, padding_value=-100)
        return self._audio(rows), labels


class CTCCollator(AudioCollator):
    def _targets(self, texts):
        return self.processor.tokenizer(texts, add_special_tokens=False).input_ids

    def unalignable(self, dataset, output_lengths):
        table = dataset.table
        # В кэше PCM16. Считаем точные длины без распаковки аудио.
        samples = torch.tensor(pc.binary_length(table["pcm"]).to_pylist()) // 2
        frames = output_lengths(samples).tolist()
        targets = self._targets(table["text"].to_pylist())
        tokenizer = self.processor.tokenizer
        excluded = []
        for i, (seq, available) in enumerate(zip(targets, frames, strict=True)):
            uid = table["utt_id"][i].as_py()
            if not seq or tokenizer.unk_token_id in seq or tokenizer.pad_token_id in seq:
                raise ValueError(f"Словарь CTC не покрывает эталон train: {uid}")
            # Соседним одинаковым символам нужен разделяющий blank.
            required = len(seq) + sum(a == b for a, b in pairwise(seq))
            if required > available:
                excluded.append(i)
        return excluded

    def _audio(self, rows):
        return self.processor.feature_extractor(
            [row["audio"] for row in rows],
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            return_attention_mask=True,
            padding=True,
            truncation=False,
        )

    def training_batch(self, rows):
        ids = self._targets([row["text"] for row in rows])
        labels = pad_sequence([torch.tensor(seq) for seq in ids], batch_first=True, padding_value=-100)
        return self._audio(rows), labels
