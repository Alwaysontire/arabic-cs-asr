"""Адаптация энкодера Whisper по восстановлению скрытых кадров log-Mel."""

import logging
import math
from pathlib import Path

import torch
import transformers
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common.hashing import sha256_of_file
from src.config.schemas import EncoderPretrainConfig, TrainingConfig
from src.training.blended import CONFIG_FILE
from src.training.model import WhisperASR, build_model, precision
from src.training.pretrain_data import load_audio_splits
from src.training.run import check_output

logger = logging.getLogger(__name__)


def time_mask(attention_mask, ratio, span, generator):
    """Маскируем непересекающиеся отрезки внутри реального звука, оставляя контекст."""
    mask = torch.zeros_like(attention_mask, dtype=torch.bool)
    for row, length in zip(mask, attention_mask.sum(1).tolist(), strict=True):
        if length < 2:
            raise ValueError("Для маскирования нужны как минимум два кадра")
        count = min(length - 1, max(1, round(length * ratio)))
        blocks = math.ceil(count / span)
        # Сначала отводим по одной позиции каждому отрезку, затем расширяем до span кадров.
        positions = torch.randperm(length - count + blocks, generator=generator)[:blocks].sort().values
        for i, pos in enumerate(positions.tolist()):
            start = pos + i * (span - 1)
            row[start : start + min(span, count - i * span)] = True
    return mask


def reconstruction_loss(encoder, head, features, mask):
    hidden = encoder(features.masked_fill(mask[:, None, :], 0)).last_hidden_state
    # Вторая свёртка Whisper вдвое сокращает время. На каждую позицию предсказываем пару кадров.
    target = features.transpose(1, 2)
    prediction = head(hidden).reshape_as(target)
    errors = (prediction.float() - target).abs()
    return errors.masked_fill(~mask[:, :, None], 0).sum()


def _epoch(encoder, head, loader, cfg, span, generator, optimizer=None):
    training = optimizer is not None
    encoder.train(training)
    head.train(training)
    device = head.weight.device
    total_loss, total_values, group_values = 0.0, 0, 0
    if training:
        params = [p for group in optimizer.param_groups for p in group["params"]]
        optimizer.zero_grad(set_to_none=True)
    for step, (inputs, _) in enumerate(tqdm(loader, desc="pretrain" if training else "val"), 1):
        mask = time_mask(inputs.attention_mask, cfg.mask_ratio, span, generator)
        n_values = int(mask.sum()) * inputs.input_features.shape[1]
        with torch.set_grad_enabled(training), precision(device):
            loss = reconstruction_loss(encoder, head, inputs.input_features.to(device), mask.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Неконечная ошибка реконструкции на батче {step}")
        total_loss += loss.item()
        total_values += n_values
        if training:
            loss.backward()
            group_values += n_values
            if step % cfg.gradient_accumulation_steps == 0 or step == len(loader):
                # Короткие записи и последний неполный батч дают меньше скрытых значений.
                for param in params:
                    if param.grad is not None:
                        param.grad.div_(group_values)
                nn.utils.clip_grad_norm_(params, cfg.max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                group_values = 0
    return total_loss / total_values


def pretrain(cfg: EncoderPretrainConfig, base: TrainingConfig, frozen_dir: Path | None) -> dict:
    output = check_output(base)
    manifest = Path(cfg.manifest)
    if not manifest.is_file():
        raise FileNotFoundError(f"Нет манифеста аудио для pretrain_encoder: {manifest}")
    if frozen_dir is not None and not frozen_dir.is_dir():
        raise FileNotFoundError(
            f"Нет data.frozen_dir: {frozen_dir}. Для заранее проверенного корпуса укажите data.frozen_dir=null."
        )
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Для локального примера выберите pretrain_encoder.device=cpu.")
    source = Path(base.model.model_name_or_path)
    if any((source / name).is_file() for name in ("adapter_config.json", CONFIG_FILE)):
        raise ValueError("Для pretrain_encoder нужна полная модель Whisper без адаптеров")
    asr = build_model(base)
    if not isinstance(asr, WhisperASR):
        raise ValueError("Предобучение энкодера поддерживает только Whisper")
    extractor = asr.processor.feature_extractor
    encoder = asr.model.model.encoder
    if cfg.trainable_layers > len(encoder.layers):
        raise ValueError(f"trainable_layers превышает число блоков Whisper ({len(encoder.layers)})")
    if frozen_dir is None:
        logger.warning("Проверка по манифестам v1 отключена. Нужен заранее проверенный корпус.")
    splits = load_audio_splits(manifest, frozen_dir, extractor.n_samples)
    splits["train"].exclude_validation(splits["val"])
    loaders = {
        name: DataLoader(
            dataset, batch_size=cfg.batch_size, shuffle=name == "train", collate_fn=asr.collator.inference_batch
        )
        for name, dataset in splits.items()
    }
    span = max(1, round(cfg.mask_span_ms * extractor.sampling_rate / (1000 * extractor.hop_length)))
    asr.model.requires_grad_(False)
    encoder.layers[-cfg.trainable_layers :].requires_grad_(True)
    encoder.to(cfg.device)
    if cfg.gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    head = nn.Linear(encoder.config.d_model, 2 * encoder.config.num_mel_bins).to(cfg.device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": cfg.encoder_lr},
            {"params": head.parameters(), "lr": cfg.head_lr},
        ],
        weight_decay=0.0,
        foreach=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "mode": "pretrain_encoder",
        "model": base.model.model_name_or_path,
        "revision": asr.revision,
        "config": cfg.model_dump(),
        "manifest_sha256": sha256_of_file(manifest),
        "holdout_manifests": str(frozen_dir) if frozen_dir else None,
        "data": {name: dataset.info for name, dataset in splits.items()},
        "mask_span_frames": span,
        "optimizer_steps": cfg.epochs * math.ceil(len(loaders["train"]) / cfg.gradient_accumulation_steps),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "epochs": [],
    }
    train_rng = torch.Generator().manual_seed(cfg.seed)
    for epoch in range(1, cfg.epochs + 1):
        train = _epoch(encoder, head, loaders["train"], cfg, span, train_rng, optimizer)
        # Для честного сравнения эпох каждый раз скрываем те же участки val.
        val_rng = torch.Generator().manual_seed(cfg.seed + 1)
        val = _epoch(encoder, head, loaders["val"], cfg, span, val_rng)
        logger.info("Эпоха %d, masked L1 train %.5f, val %.5f", epoch, train, val)
        report["epochs"].append(dict(epoch=epoch, train_l1=train, val_l1=val))
        if val < report.get("best_val_l1", math.inf):
            # В best/ попадут исходный текстовый декодер и адаптированный энкодер без временной головы.
            asr.save(output / "best")
            report.update(best_epoch=epoch, best_val_l1=val)
    return report
