import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from src.config.schemas import TextConfig
from src.training.data import prepare_baseline


@pytest.fixture
def examples():
    rows = []
    for i, split in enumerate(["train", "train", "val", "benchmark"]):
        pcm = np.full(8000, i, dtype="<i2")
        rows.append(
            dict(
                utt_id=str(i),
                source="fixture",
                split=split,
                source_split={"train": "train", "val": "dev", "benchmark": "test"}[split],
                duration=0.5,
                text="a b" if i else "a",
                raw_text="a b" if i else "a",
                langs="en en" if i else "en",
                label_provenance="human_reference",
                pcm16k_sha256=sha256(pcm.tobytes()).hexdigest(),
                is_synthetic=False,
                sft_eligible=split == "train",
            )
        )
    rows[2].update(text="اهلا b", raw_text="اهلا b", langs="ar en")
    return pd.DataFrame(rows)


@pytest.fixture
def prepared(tmp_path, monkeypatch, examples):
    def audio(df):
        for uid in reversed(df.utt_id.tolist()):
            yield uid, np.full(8000, int(uid) / 32768, dtype=np.float32)

    monkeypatch.setattr("src.training.data.iter_audio", audio)
    info = prepare_baseline(examples, tmp_path, TextConfig())
    (tmp_path / "info.json").write_text(json.dumps(info))
    return tmp_path


@pytest.fixture
def local_whisper(tmp_path):
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    path = tmp_path / "model"
    tokens = ["a", "b", "Ġ", "<|endoftext|>", "<|startoftranscript|>"]
    tokens += [f"<|{code}|>" for code in LANGUAGES]
    tokens += ["<|translate|>", "<|transcribe|>", "<|notimestamps|>"]
    vocab = {token: i for i, token in enumerate(tokens)}
    tokenizer = WhisperTokenizer(
        vocab=vocab, merges=[], pad_token="<|endoftext|>", additional_special_tokens=tokens[4:]
    )
    processor = WhisperProcessor(WhisperFeatureExtractor(feature_size=8, chunk_length=1), tokenizer)
    processor.save_pretrained(path)
    config = WhisperConfig(
        vocab_size=len(tokens),
        num_mel_bins=8,
        d_model=8,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=1,
        decoder_attention_heads=1,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_source_positions=50,
        max_target_positions=16,
        pad_token_id=3,
        bos_token_id=3,
        eos_token_id=3,
        decoder_start_token_id=4,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    model = WhisperForConditionalGeneration(config)
    gen = model.generation_config
    gen.is_multilingual = True
    gen.lang_to_id = {"<|ar|>": vocab["<|ar|>"]}
    gen.task_to_id = {"transcribe": vocab["<|transcribe|>"]}
    gen.no_timestamps_token_id = vocab["<|notimestamps|>"]
    model.save_pretrained(path)
    return path


@pytest.fixture
def local_encoder(tmp_path):
    from transformers import (
        Wav2Vec2Config,
        Wav2Vec2FeatureExtractor,
        Wav2Vec2ForPreTraining,
    )

    path = tmp_path / "encoder"
    config = Wav2Vec2Config(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=16,
        conv_dim=[8] * 7,
        num_conv_pos_embedding_groups=1,
        feat_extract_norm="layer",
        layerdrop=0.0,
    )
    Wav2Vec2ForPreTraining(config).save_pretrained(path)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save_pretrained(path)
    return path
