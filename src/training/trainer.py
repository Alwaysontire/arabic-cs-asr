"""Оптимизатор, расписание learning rate и шаги обучения ASR."""

import math

import torch
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from src.config.schemas import TrainingConfig
from src.training.model import precision


def build_optimizer(model, cfg: TrainingConfig, batches: int):
    trainer = cfg.trainer
    steps = trainer.epochs * math.ceil(batches / trainer.gradient_accumulation_steps)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=cfg.optimizer.learning_rate,
        weight_decay=cfg.optimizer.weight_decay,
        foreach=False,
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * cfg.scheduler.warmup_ratio), steps)
    return optimizer, scheduler, steps


def train_epoch(asr, loader, optimizer, scheduler, trainer):
    model = asr.model
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_asr, total_router, total_tokens, group_tokens = 0.0, 0.0, 0, 0
    weight = trainer.router_loss_weight
    for step, (inputs, labels, targets) in enumerate(tqdm(loader, desc="train"), 1):
        counts = labels.ne(-100).sum(1)
        n_tokens = int(counts.sum())
        inputs = inputs.to(model.device)
        with asr.route(inputs):
            with precision(model.device):
                loss = asr.loss_sum(inputs, labels.to(model.device), n_tokens)
            total_asr += loss.item()
            if asr.blend:
                # Вес реплики при накоплении не должен зависеть от длин соседей в батче.
                ce = torch.nn.functional.cross_entropy(
                    asr.blend.logits, targets.to(model.device), reduction="none"
                )
                router_loss = (ce * counts.to(model.device)).sum()
                total_router += router_loss.item()
                loss = loss + weight * router_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Неконечный loss на батче {step}")
            loss.backward()
        total_tokens += n_tokens
        group_tokens += n_tokens
        if step % trainer.gradient_accumulation_steps == 0 or step == len(loader):
            # Усредняем по непустым токенам всей группы, включая последний неполный батч.
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.div_(group_tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            group_tokens = 0
    stats = {}
    if asr.blend:
        stats.update(train_asr_loss=total_asr / total_tokens, train_router_loss=total_router / total_tokens)
    return (total_asr + weight * total_router) / total_tokens, stats
