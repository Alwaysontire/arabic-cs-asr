import json
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf
import torch
from pydantic import ValidationError
from transformers import WhisperForConditionalGeneration

from src.config.schemas import EncoderPretrainConfig
from src.nodes.pretrain_encoder import pretrain_encoder_node
from src.pipeline_registry import register_pipelines
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS
from src.training.pretrain_encoder import reconstruction_loss, time_mask


@pytest.fixture
def params():
    return CONFIG_LOADER_CLASS(conf_source="conf", **CONFIG_LOADER_ARGS)["parameters"]["pretrain_encoder"]


def test_independent_pipeline(params):
    pipelines = register_pipelines()
    stage = pipelines.pop("pretrain_encoder")
    assert stage.inputs() == {"params:pretrain_encoder", "params:model", "params:paths", "params:data"}
    assert stage.outputs() == {"encoder_report"}
    assert all(not set(stage.nodes).intersection(p.nodes) for p in pipelines.values())
    assert EncoderPretrainConfig(**params).manifest == "data/unlabeled/manifest.jsonl"
    for key in ("mask_ratio", "mask_span_ms", "encoder_lr", "head_lr", "trainable_layers", "batch_size"):
        with pytest.raises(ValidationError):
            EncoderPretrainConfig(**{**params, key: 0})


def test_mask_respects_padding_and_seed():
    lengths = torch.tensor([2, 9, 33, 99, 3000])
    valid = torch.arange(3000) < lengths[:, None]
    generator = torch.Generator().manual_seed(7)
    mask = time_mask(valid, 0.15, 10, generator)
    assert not mask[~valid].any()
    assert mask.sum(1).tolist() == [1, 1, 5, 15, 450]
    assert not torch.equal(mask, time_mask(valid, 0.15, 10, generator))
    assert torch.equal(mask, time_mask(valid, 0.15, 10, generator.manual_seed(7)))


def test_masked_input_and_loss():
    from types import SimpleNamespace

    def encoder(x):
        torch.testing.assert_close(x, torch.tensor([[[1., 0., 3., 0., 9., 9.]]]))
        return SimpleNamespace(last_hidden_state=torch.zeros(1, 3, 2))

    features = torch.tensor([[[1., -2., 3., 4., 9., 9.]]])
    mask = torch.tensor([[False, True, False, True, False, False]])
    assert reconstruction_loss(encoder, torch.nn.Identity(), features, mask).item() == 6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_encoder_only_updates_last_block(params, local_whisper, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    original = WhisperForConditionalGeneration.from_pretrained(local_whisper)
    original.model.encoder.layers.append(deepcopy(original.model.encoder.layers[0]))
    original.config.encoder_layers = 2
    original.save_pretrained(local_whisper)
    manifest = tmp_path / "manifest.jsonl"
    with manifest.open("w") as file:
        for i, split in enumerate(("train", "train", "val")):
            path = tmp_path / f"{i}.wav"
            samples = np.arange([20000, 6400, 8000][i])
            sf.write(path, np.sin(samples * (i + 1) * 0.03), 16000)
            row = dict(utt_id=str(i), group=f"group-{i}", audio_filepath=path.name, split=split)
            print(json.dumps(row), file=file)
    output = tmp_path / "pretrain"
    params.update(
        manifest=str(manifest), device=device, trainable_layers=1, epochs=2, batch_size=1,
        gradient_accumulation_steps=2, encoder_lr=1e-3,
    )
    args = (
        params, {"model_name_or_path": str(local_whisper)},
        {"output_dir": str(output), "data_dir": "unused"}, {},
    )
    with pytest.raises(FileNotFoundError, match="frozen_dir"):
        pretrain_encoder_node(*args[:3], {"frozen_dir": str(tmp_path / "missing")})
    report = pretrain_encoder_node(*args)
    assert report["data"]["train"]["n"] == 3 and report["data"]["val"]["n"] == 1
    assert report["optimizer_steps"] == 4 and len(report["epochs"]) == 2
    assert report["best_val_l1"] == min(e["val_l1"] for e in report["epochs"])
    assert report["best_epoch"] == min(report["epochs"], key=lambda e: e["val_l1"])["epoch"]
    assert "benchmark" not in report
    trained = WhisperForConditionalGeneration.from_pretrained(output / "best").state_dict()
    assert trained.keys() == original.state_dict().keys()
    changed = {k for k, v in original.state_dict().items() if not torch.equal(v, trained[k])}
    assert changed and all(name.startswith("model.encoder.layers.1.") for name in changed)
    with pytest.raises(FileExistsError):
        pretrain_encoder_node(*args)


def test_split_rejects_audio_copied_with_another_name(params, local_whisper, tmp_path):
    data = np.sin(np.arange(8000) * 0.02)
    manifest = tmp_path / "copies.jsonl"
    with manifest.open("w") as file:
        for split in ("train", "val"):
            path = tmp_path / f"{split}.wav"
            sf.write(path, data, 16000)
            print(json.dumps(dict(audio_filepath=path.name, group=split, split=split, utt_id=split)), file=file)
    params.update(manifest=str(manifest), device="cpu", trainable_layers=1, epochs=1)
    with pytest.raises(ValueError, match="PCM"):
        pretrain_encoder_node(
            params, {"model_name_or_path": str(local_whisper)},
            {"output_dir": str(tmp_path / "output"), "data_dir": "unused"}, {},
        )
