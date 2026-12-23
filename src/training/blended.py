"""Языковые LoRA с одной акустической смесью на реплику."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from src.common.io import read_json, write_json
from src.common.paths import atomic_write
from src.config.schemas import ASRModelConfig, LoRAConfig

LANGUAGES = ("ar", "en", "fr")
CONFIG_FILE = "blended_config.json"
WEIGHTS_FILE = "blended_model.pt"


def language_targets(rows):
    """Мягкие цели только для train. Порядок языков совпадает с блоками A и B."""
    targets = []
    for row in rows:
        tags = (row.get("langs") or "").split()
        if not tags or len(tags) != len(row["text"].split()) or set(tags).difference(LANGUAGES):
            raise ValueError(f"Некорректные метки langs в train: {row['utt_id']}")
        targets.append([tags.count(lang) / len(tags) for lang in LANGUAGES])
    return torch.tensor(targets, dtype=torch.float32)


class LanguageRouter(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.frames = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 128), nn.GELU())
        self.classifier = nn.Linear(128, len(LANGUAGES))

    def forward(self, features, lengths):
        # Обе свёрточные части выдают [batch, channels, time] до первого слоя внимания.
        frames = self.frames(features.transpose(1, 2))
        valid = torch.arange(frames.shape[1], device=frames.device) < lengths[:, None]
        pooled = frames.float().masked_fill(~valid.unsqueeze(-1), 0).sum(1) / lengths[:, None].clamp_min(1)
        return self.classifier(pooled).float()


class BlendedLinear(nn.Module):
    def __init__(self, base: nn.Linear, cfg: LoRAConfig):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = cfg.alpha / cfg.r
        self.dropout = nn.Dropout(cfg.dropout)
        self.lora_A = nn.Linear(base.in_features, len(LANGUAGES) * cfg.r, bias=False)
        self.lora_B = nn.Linear(len(LANGUAGES) * cfg.r, base.out_features, bias=False)
        nn.init.zeros_(self.lora_B.weight)
        self.weights = None

    def forward(self, x):
        if self.weights is None or x.shape[0] != self.weights.shape[0]:
            raise RuntimeError("Для Blended LoRA нужна смесь по аудио текущего батча")
        # Блоки ранга r независимы. Взвешиваем A_i x до суммирования B_i(A_i x).
        blocks = self.lora_A(self.dropout(x)).unflatten(-1, (len(LANGUAGES), -1))
        mixed = blocks * self.weights[:, None, :, None].to(blocks.dtype)
        return self.base(x) + self.scale * self.lora_B(mixed.flatten(-2))


class BlendedLoRA:
    def __init__(self, model, cfg: ASRModelConfig, revision):
        self.config = cfg.model_copy(update={"revision": revision})
        self.model = model.requires_grad_(False)
        if model.config.model_type == "whisper":
            self.frontend = model.model.encoder.conv2
            channels = self.frontend.out_channels
        else:
            model.wav2vec2.freeze_feature_encoder()
            model.lm_head.requires_grad_(True)
            self.frontend = model.wav2vec2.feature_extractor
            channels = model.config.conv_dim[-1]
        model.language_router = LanguageRouter(channels)
        self.layers = []
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and name.split(".")[-1] in cfg.lora.target_modules:
                layer = BlendedLinear(module, cfg.lora)
                model.set_submodule(name, layer)
                self.layers.append(layer)
        if not self.layers:
            raise ValueError("Не найдены проекции для Blended LoRA")

    @contextmanager
    def route(self, attention_mask):
        lengths = attention_mask.sum(-1)
        if self.model.config.model_type == "whisper":
            lengths = (lengths + 1) // 2
        else:
            lengths = self.model._get_feat_extract_output_lengths(lengths)

        def activate(module, args, features):
            self.logits = self.model.language_router(features, lengths)
            weights = self.logits.softmax(-1)
            for layer in self.layers:
                layer.weights = weights

        # Один проход свёрток. Смесь нужна и при пересчёте слоёв в backward с checkpointing.
        try:
            with self.frontend.register_forward_hook(activate):
                yield
        finally:
            self.logits = None
            for layer in self.layers:
                layer.weights = None

    def _parameters(self):
        return {k: v for k, v in self.model.named_parameters() if v.requires_grad}

    def save(self, directory: Path):
        with atomic_write(directory / WEIGHTS_FILE) as file:
            torch.save({k: v.detach().cpu() for k, v in self._parameters().items()}, file)
        write_json(directory / CONFIG_FILE, {"model": self.config.model_dump(), "languages": LANGUAGES})

    @staticmethod
    def read_config(directory: Path):
        saved = read_json(directory / CONFIG_FILE)
        cfg = ASRModelConfig.from_saved(saved["model"])
        if not cfg.lora.enabled or cfg.lora.mode != "blended" or tuple(saved["languages"]) != LANGUAGES:
            raise ValueError("Несовместимая конфигурация Blended LoRA")
        return cfg

    def load(self, directory: Path):
        state = torch.load(directory / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        if state.keys() != self._parameters().keys():
            raise ValueError("Набор параметров Blended LoRA не совпадает с моделью")
        self.model.load_state_dict(state, strict=False)
