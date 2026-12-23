"""Настройки арабского ASR и сохранение модели вместе с процессором."""

from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model

from src.config.schemas import TrainingConfig
from src.data.audio import TARGET_SR
from src.training.backbone import load_backbone
from src.training.blended import BlendedLoRA, language_targets
from src.training.collators import CTCCollator, WhisperCollator

WHISPER_DECODE = dict(language="ar", task="transcribe", return_timestamps=False, do_sample=False, num_beams=1)


def precision(device):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()
    )


class ASRModel:
    def __init__(self, model, processor, revision):
        self.model = model
        self.processor = processor
        self.revision = revision
        self.blend = None

    @property
    def backbone(self):
        return self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model

    def training_batch(self, rows):
        inputs, labels = self.collator.training_batch(rows)
        targets = language_targets(rows) if self.blend else None
        return inputs, labels, targets

    def route(self, inputs):
        return self.blend.route(inputs.attention_mask) if self.blend else nullcontext()

    def transcribe(self, inputs):
        with self.route(inputs):
            return self._transcribe(inputs)

    def save(self, directory: Path) -> None:
        if self.blend:
            self.blend.save(directory)
        elif isinstance(self.model, PeftModel):
            # У акустического энкодера Wav2Vec2 нет входных эмбеддингов токенов.
            self.model.save_pretrained(directory, save_embedding_layers=False)
        else:
            self.model.save_pretrained(directory)
        self.processor.save_pretrained(directory)


class WhisperASR(ASRModel):
    decode = WHISPER_DECODE

    def __init__(self, model, processor, revision):
        super().__init__(model, processor, revision)
        self.collator = WhisperCollator(processor)
        tokenizer = processor.tokenizer
        tokenizer.set_prefix_tokens(
            language=self.decode["language"],
            task=self.decode["task"],
            predict_timestamps=self.decode["return_timestamps"],
        )
        start, arabic, transcribe, no_times = tokenizer.prefix_tokens
        if (
            start != model.config.decoder_start_token_id
            or tokenizer.convert_ids_to_tokens(arabic) != "<|ar|>"
        ):
            raise ValueError("Нужна многоязычная модель Whisper с совместимым токенизатором")
        # У некоторых локальных чекпойнтов отсутствуют служебные поля генерации Whisper.
        gen = self.backbone.generation_config
        if not hasattr(gen, "lang_to_id") or not hasattr(gen, "task_to_id"):
            settings = gen.to_dict()
            settings.pop("_from_model_config", None)
            settings.update(
                lang_to_id={"<|ar|>": arabic},
                task_to_id={"transcribe": transcribe},
                is_multilingual=True,
                no_timestamps_token_id=no_times,
            )
            self.backbone.generation_config = transformers.GenerationConfig(**settings)

    def excluded_indices(self, train):
        self.collator.validate_targets(train, self.model.config.max_target_positions)
        return []

    def loss_sum(self, inputs, labels, n_tokens):
        return self.model(**inputs, labels=labels, use_cache=False).loss * n_tokens

    def _transcribe(self, inputs):
        tokens = self.model.generate(**inputs, **self.decode)
        return self.processor.tokenizer.batch_decode(tokens, skip_special_tokens=True)


class Wav2Vec2CTC(ASRModel):
    decode = {"method": "ctc_greedy"}

    def __init__(self, model, processor, revision):
        super().__init__(model, processor, revision)
        self.collator = CTCCollator(processor)
        tokenizer = processor.tokenizer
        if tokenizer.pad_token_id != model.config.pad_token_id or len(tokenizer) != model.config.vocab_size:
            raise ValueError("Размер словаря или blank CTC не совпадает с моделью")

    def excluded_indices(self, train):
        return self.collator.unalignable(train, self.model._get_feat_extract_output_lengths)

    def loss_sum(self, inputs, labels, n_tokens):
        # В backbone для CTC задана редукция sum. Нормализация общая для всей группы батчей.
        return self.model(**inputs, labels=labels).loss

    def _transcribe(self, inputs):
        tokens = self.model(**inputs).logits.argmax(dim=-1).cpu()
        lengths = self.model._get_feat_extract_output_lengths(inputs.attention_mask.sum(-1)).tolist()
        # Не декодируем паддинг. Токенизатор объединяет повторы до удаления blank.
        ids = [row[:n].tolist() for row, n in zip(tokens, lengths, strict=True)]
        return self.processor.tokenizer.batch_decode(ids)


def build_model(cfg: TrainingConfig, checkpoint: Path | None = None, *, train=None):
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Для проверки на CPU выберите маленькую модель и device=cpu.")
    transformers.set_seed(cfg.trainer.seed)
    model, processor, revision, blend = load_backbone(cfg.model, checkpoint, train=train)
    if processor.feature_extractor.sampling_rate != TARGET_SR:
        raise ValueError("Процессор должен принимать аудио 16 кГц")
    architecture = {"whisper": WhisperASR, "wav2vec2": Wav2Vec2CTC}[model.config.model_type]
    asr = architecture(model, processor, revision)
    asr.blend = blend
    lora = cfg.model.lora if cfg.model.lora.enabled and train is not None and checkpoint is None else None
    if lora and lora.mode == "blended":
        asr.blend = BlendedLoRA(model, cfg.model, revision)
    elif lora:
        # Общая обёртка PEFT сохраняет аудиовходы Whisper и Wav2Vec2.
        config = LoraConfig(
            r=lora.r,
            lora_alpha=lora.alpha,
            lora_dropout=lora.dropout,
            target_modules=lora.target_modules,
            modules_to_save=["lm_head"] if isinstance(asr, Wav2Vec2CTC) else None,
        )
        asr.model = get_peft_model(model, config, revision=revision)
    asr.model.to(cfg.device)
    return asr
