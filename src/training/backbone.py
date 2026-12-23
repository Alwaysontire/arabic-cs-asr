"""Загрузка весов и процессора одной ревизии по конфигурации Hugging Face."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftConfig, PeftModel
from transformers import (
    AutoConfig,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from src.config.schemas import ASRModelConfig
from src.training.blended import CONFIG_FILE, BlendedLoRA


def train_tokenizer(texts: list[str]) -> Wav2Vec2CTCTokenizer:
    # У предобученного энкодера ещё нет словаря ASR. Берём символы только из train.
    chars = set("".join(texts))
    if "|" in chars:
        raise ValueError("Символ | зарезервирован для разделения слов CTC")
    tokens = ["<pad>", "<unk>", "|", *sorted(chars - {" "})]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "vocab.json"
        path.write_text(json.dumps({s: i for i, s in enumerate(tokens)}), encoding="utf-8")
        return Wav2Vec2CTCTokenizer(str(path), bos_token=None, eos_token=None)


def _ctc_processor(source, config, revision, train, adapter):
    if config.add_adapter or getattr(config, "adapter_attn_dim", None):
        raise ValueError("Встроенные адаптеры Wav2Vec2 пока не поддерживаются")
    if adapter is not None:
        # При обучении с исходного энкодера словарь был построен по train.
        processor = Wav2Vec2Processor.from_pretrained(adapter)
        config.vocab_size = len(processor.tokenizer)
        config.pad_token_id = processor.tokenizer.pad_token_id
        return processor
    architectures = set(config.architectures or [])
    if "Wav2Vec2ForCTC" in architectures:
        return Wav2Vec2Processor.from_pretrained(source, revision=revision)
    if not architectures.intersection({"Wav2Vec2Model", "Wav2Vec2ForPreTraining"}):
        raise ValueError(f"Неизвестный тип чекпойнта Wav2Vec2: {sorted(architectures)}")
    if train is None:
        raise ValueError("У энкодера нет обученной CTC-головы. Сначала запустите training.")

    tokenizer = train_tokenizer(train.table["text"].to_pylist())
    config.vocab_size = len(tokenizer)
    config.pad_token_id = tokenizer.pad_token_id
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(source, revision=revision)
    return Wav2Vec2Processor(extractor, tokenizer)


def load_backbone(cfg: ASRModelConfig, checkpoint: Path | None = None, *, train=None):
    if checkpoint is not None and not checkpoint.is_dir():
        raise FileNotFoundError(f"Не найден лучший чекпойнт: {checkpoint}")
    source = checkpoint or cfg.model_name_or_path
    requested = cfg.revision if checkpoint is None else None
    adapter = None
    blended = (Path(source) / CONFIG_FILE).is_file()
    if blended or (Path(source) / "adapter_config.json").is_file():
        if train is not None:
            raise ValueError("Для нового обучения укажите базовую модель вместо каталога адаптера.")
        adapter = Path(source)
        if blended:
            cfg = BlendedLoRA.read_config(adapter)
            source, requested = cfg.model_name_or_path, cfg.revision
        else:
            saved = PeftConfig.from_pretrained(adapter)
            source, requested = saved.base_model_name_or_path, saved.revision
    config = AutoConfig.from_pretrained(source, revision=requested)
    revision = getattr(config, "_commit_hash", None) or requested
    kwargs = dict(config=config, revision=revision, dtype=torch.float32)
    if config.model_type == "whisper":
        model = WhisperForConditionalGeneration.from_pretrained(source, **kwargs)
        processor = WhisperProcessor.from_pretrained(adapter or source, revision=revision)
    elif config.model_type == "wav2vec2":
        processor = _ctc_processor(source, config, revision, train if checkpoint is None else None, adapter)
        config.ctc_loss_reduction = "sum"
        config.ctc_zero_infinity = False
        config.apply_spec_augment = False
        model = Wav2Vec2ForCTC.from_pretrained(source, **kwargs)
    else:
        raise ValueError(f"Архитектура {config.model_type} не поддерживается. Доступны whisper и wav2vec2.")
    blend = None
    if blended:
        blend = BlendedLoRA(model, cfg, revision)
        blend.load(adapter)
    elif adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    return model, processor, revision, blend
