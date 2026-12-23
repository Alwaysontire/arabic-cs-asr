"""Pydantic-модели конфига пайплайна (по одной на секцию ``params:*``)"""


from __future__ import annotations
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    """Базовая модель со строгой валидацией"""
    model_config = ConfigDict(extra="forbid")


SplitName = Literal["train", "validation", "test"]
Lang = Literal["ar", "en", "fr"]
ForeignLang = Literal["en", "fr"]


# --- data --------------------------------------------------------------------

class DataSourceConfig(_StrictModel):
    """Один источник реальной речи: манифесты на диске или датасет HF"""

    name: str
    enabled: bool = True
    kind: Literal["manifest", "hf"]
    path: str | None = None
    hf_config: str | None = None
    splits: dict[SplitName, str]
    column_map: dict[str, str] = Field(default_factory=lambda: {"audio": "audio", "text": "text"})
    dialect: str | None = None

    @model_validator(mode="after")
    def _check_columns(self) -> DataSourceConfig:
        missing = {"audio", "text"} - set(self.column_map)
        if missing:
            raise ValueError(f"data.sources.{self.name}.column_map: нет обязательных ключей {sorted(missing)}")
        return self


class DataConfig(_StrictModel):
    frozen_dir: str | None = None
    audio_dir: str = "data/audio"
    val_fraction: float = Field(0.05, ge=0.0, lt=1.0)
    seed: int = 42
    sources: dict[str, dict] = Field(default_factory=dict)

    def enabled_sources(self) -> list[DataSourceConfig]:
        sources = [DataSourceConfig(name=name, **cfg) for name, cfg in self.sources.items()]
        return [s for s in sources if s.enabled]


# --- text --------------------------------------------------------------------

class NormalizeConfig(_StrictModel):
    remove_diacritics: bool = True
    remove_tatweel: bool = True
    normalize_alef: bool = True
    normalize_ya: bool = False
    normalize_ta_marbuta: bool = False
    arabic_digits: bool = True
    lowercase_latin: bool = True
    remove_punct: bool = True


class LangIdConfig(_StrictModel):
    latin_backend: Literal["heuristic", "lingua"] = "lingua"
    lingua_min_words: int = 2
    default_latin: ForeignLang = "en"


class MarkupConfig(_StrictModel):
    """Явная разметка code-switching в таргете"""

    style: Literal["none", "switch", "span"] = "none"
    switch_token: str = "<|cs|>"
    open_tokens: dict[ForeignLang, str] = Field(default_factory=lambda: {"en": "<|cs_en|>", "fr": "<|cs_fr|>"})
    close_token: str = "<|cs_end|>"

    def special_tokens(self) -> list[str]:
        """Токены, которые нужно добавить в словарь модели при текущем стиле"""
        if self.style == "switch":
            return [self.switch_token]
        if self.style == "span":
            return [*self.open_tokens.values(), self.close_token]
        return []

    def all_tokens(self) -> list[str]:
        """Все возможные токены разметки (для очистки текста независимо от стиля)"""
        return [self.switch_token, *self.open_tokens.values(), self.close_token]


class TextConfig(_StrictModel):
    normalize: NormalizeConfig = Field(default_factory=NormalizeConfig)
    langid: LangIdConfig = Field(default_factory=LangIdConfig)
    markup: MarkupConfig = Field(default_factory=MarkupConfig)


# --- synthesis ---------------------------------------------------------------

class CorpusSourceConfig(_StrictModel):
    name: str
    enabled: bool = True
    kind: Literal["hf", "parquet", "jsonl", "txt"]
    path: str | None = None
    hf_config: str | None = None
    split: str = "train"
    text_field: str = "text"
    messages_field: str | None = None
    max_items: int | None = None
    passthrough: bool = Field(False, description="Текст уже code-switched: LLM-переписывание не нужно")


class CodeSwitchGenConfig(_StrictModel):
    enabled: bool = False
    endpoint: str = "http://localhost:8000/v1"
    model: str
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.8
    max_workers: int = 16
    timeout: float = 120
    domain: str
    dialects: list[str]
    foreign_langs: dict[ForeignLang, float]
    dialect_foreign_override: dict[str, dict[ForeignLang, float]] = Field(default_factory=dict)
    min_cs_ratio: float = 0.05
    max_cs_ratio: float = 0.6
    max_tokens: int = 512
    retries: int = 3


class SpeakerPrompt(_StrictModel):
    """Голос-промпт для zero-shot клонирования: живая запись + её точная транскрипция"""

    name: str
    wav: str
    text: str
    dialect: str | None = None


class PromptMiningConfig(_StrictModel):
    """Автоподбор промптов из реальных данных (asr_dataset): та же акустика, что в тесте"""

    enabled: bool = True
    min_duration: float = 4.0
    max_duration: float = 15.0
    max_per_dialect: int = 20
    max_per_speaker: int = 1
    prefer_cs: bool = True
    sources: list[str] | None = None


class PromptsConfig(_StrictModel):
    manual: list[SpeakerPrompt] = Field(default_factory=list)
    from_dataset: PromptMiningConfig = Field(default_factory=PromptMiningConfig)


class TTSConfig(_StrictModel):
    endpoint: str
    timeout: float = 180
    max_workers: int = 4
    retries: int = 3
    sample_rate: int = 16000
    audio_dir: str = "data/synthesis/audio"
    language: str | None = Field(None, description="Тег языка FireRedTTS3; None — автоопределение")
    do_tn: bool = False
    assign: Literal["dialect", "random"] = "dialect"
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)


class RoundTripConfig(_StrictModel):
    enabled: bool = True
    judge_model: str = "openai/whisper-large-v3"
    judge_language: str | None = None
    batch_size: int = 16
    num_beams: int = 1
    max_duration: float = 30.0
    device: str = "auto"
    # matrix — судья проверяет только арабскую часть (Whisper слаб на вставках и иначе
    # бракует именно code-switching); full — весь текст, включая вставки
    judge_scope: Literal["matrix", "full"] = "matrix"
    max_cer: float = 0.15
    max_wer: float = 0.35
    min_cs_recall: float | None = None
    min_len_ratio: float = 0.7
    max_len_ratio: float = 1.3
    min_chars_per_sec: float = 4.0
    max_chars_per_sec: float = 30.0


class SynthesisConfig(_StrictModel):
    seed: int = 42
    max_sentences: int = 20000
    min_words: int = 4
    max_words: int = 40
    corpus: dict[str, dict]
    codeswitch: CodeSwitchGenConfig
    tts: TTSConfig
    roundtrip: RoundTripConfig = Field(default_factory=RoundTripConfig)

    def enabled_corpus(self) -> list[CorpusSourceConfig]:
        sources = [CorpusSourceConfig(name=name, **cfg) for name, cfg in self.corpus.items()]
        return [s for s in sources if s.enabled]


class LoRAConfig(_StrictModel):
    enabled: bool = Field(False, strict=True)
    mode: Literal["standard", "blended"] = "standard"
    r: int = Field(16, gt=0)
    alpha: int = Field(32, gt=0)
    dropout: float = Field(0.05, ge=0, lt=1)
    target_modules: list[Literal["q_proj", "k_proj", "v_proj", "out_proj"]] = Field(
        default_factory=lambda: ["q_proj", "v_proj"], min_length=1
    )


class ASRModelConfig(_StrictModel):
    model_name_or_path: str = Field(min_length=1)
    revision: str = Field("main", min_length=1)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)

    @classmethod
    def from_saved(cls, data: dict) -> ASRModelConfig:
        # Прежний флаг поддерживаем только при чтении сохранённых запусков.
        fields = data.copy()
        lora = fields.pop("lora", None) or {}
        if "LoRA_enable" in fields and "enabled" not in lora:
            lora = {**lora, "enabled": fields.pop("LoRA_enable")}
        return cls(**fields, lora=lora)


class EncoderPretrainConfig(_StrictModel):
    """Отдельная адаптация Whisper на аудио без транскрипций."""

    model_config = ConfigDict(allow_inf_nan=False)
    manifest: str = Field(min_length=1)
    device: Literal["cuda", "cpu", "mps"]
    trainable_layers: int = Field(gt=0)
    mask_ratio: float = Field(gt=0, lt=1)
    mask_span_ms: int = Field(gt=0)
    encoder_lr: float = Field(gt=0)
    head_lr: float = Field(gt=0)
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    gradient_checkpointing: bool
    max_grad_norm: float = Field(gt=0)
    seed: int = Field(ge=0, lt=2**32)


class BaselinePaths(_StrictModel):
    data_dir: str
    output_dir: str


class OptimizerConfig(_StrictModel):
    name: Literal["adamw"] = "adamw"
    learning_rate: float = Field(1e-5, gt=0)
    weight_decay: float = Field(0.01, ge=0)


class SchedulerConfig(_StrictModel):
    name: Literal["linear"] = "linear"
    warmup_ratio: float = Field(0.05, ge=0, lt=1)


class TrainerConfig(_StrictModel):
    epochs: int = Field(3, gt=0)
    batch_size: int = Field(2, gt=0)
    eval_batch_size: int = Field(4, gt=0)
    gradient_accumulation_steps: int = Field(8, gt=0)
    gradient_checkpointing: bool = True
    max_grad_norm: float = Field(1.0, gt=0)
    router_loss_weight: float = Field(1.0, gt=0, allow_inf_nan=False)
    seed: int = 42


class TrainingConfig(_StrictModel):
    """Параметры дообучения ASR и общей валидации."""

    model: ASRModelConfig
    paths: BaselinePaths
    device: Literal["cuda", "cpu", "mps"] = "cuda"
    evaluate_benchmark: bool = True
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
