import json

import pytest
import torch
from pydantic import ValidationError

from src.config.schemas import ASRModelConfig, LoRAConfig, TextConfig, TrainingConfig
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS
from src.training.blended import BlendedLinear, BlendedLoRA, LanguageRouter, language_targets
from src.training.datasets import SpeechDataset
from src.training.model import build_model
from src.training.run import fit, zero_shot
from src.training.trainer import build_optimizer, train_epoch


def settings(env, **overrides):
    loader = CONFIG_LOADER_CLASS(conf_source="conf", env=env, runtime_params=overrides, **CONFIG_LOADER_ARGS)
    params = loader["parameters"]
    return TrainingConfig(model=params["model"], paths=params["paths"], **params["training"])


def test_lora_environment():
    base = settings("local")
    lora = settings("local", model={"lora": {"enabled": True}})
    assert base.model.lora.enabled is False
    assert base.optimizer.learning_rate == 1e-5
    assert base.model.lora == LoRAConfig()
    assert lora.model.lora == base.model.lora.model_copy(update={"enabled": True})
    assert lora == settings("lora")
    assert base == settings("lora", model={"lora": {"enabled": False}})
    assert lora.model.lora.target_modules == ["q_proj", "v_proj"]
    assert lora.model.lora.mode == "standard"
    assert lora.model.model_name_or_path == base.model.model_name_or_path
    assert lora.optimizer.learning_rate == 1e-4
    assert lora.trainer == base.trainer and lora.paths == base.paths
    assert lora.evaluate_benchmark == base.evaluate_benchmark


def test_lora_override():
    cfg = settings(
        "local", model={"lora": {"enabled": True, "r": 8}},
        training={"optimizer": {"learning_rate": 3e-4}},
    )
    assert cfg.optimizer.learning_rate == 3e-4
    assert cfg.model.lora.r == 8 and cfg.model.lora.alpha == 32
    with pytest.raises(ValidationError, match="enabled"):
        settings("local", model={"lora": {"enabled": "invalid"}})
    with pytest.raises(ValidationError, match="router_loss_weight"):
        settings("local", training={"trainer": {"router_loss_weight": 0}})


def test_legacy_flag_only_in_saved_models(tmp_path):
    model = settings("lora").model.model_dump()
    model["lora"]["mode"] = "blended"
    model["LoRA_enable"] = model["lora"].pop("enabled")
    saved = {"model": model, "languages": ["ar", "en", "fr"]}
    (tmp_path / "blended_config.json").write_text(json.dumps(saved))
    restored = BlendedLoRA.read_config(tmp_path)
    assert restored.lora.enabled and restored.lora.mode == "blended"
    assert "LoRA_enable" not in restored.model_dump()
    with pytest.raises(ValidationError, match="LoRA_enable"):
        settings("local", model={"LoRA_enable": True})


@pytest.mark.parametrize(
    "key,value", [("r", 0), ("alpha", 0), ("dropout", 1), ("target_modules", []), ("mode", "invalid")]
)
def test_bad_lora_config(key, value):
    model = settings("lora").model.model_dump()
    model["lora"][key] = value
    with pytest.raises(ValidationError):
        ASRModelConfig(**model)


@pytest.fixture(params=["local_whisper", "local_encoder"])
def lora_config(request, prepared):
    cfg = settings("local", model={"lora": {"enabled": True}})
    cfg.model.model_name_or_path = str(request.getfixturevalue(request.param))
    cfg.model.lora.r = 2
    cfg.device = "cpu"
    cfg.paths.data_dir = str(prepared)
    cfg.paths.output_dir = str(prepared / "lora")
    cfg.trainer.epochs = 1
    cfg.scheduler.warmup_ratio = 0.0
    return cfg


def test_lora_disabled_with_base_parameters(lora_config, prepared):
    cfg = lora_config
    cfg.model.lora.enabled = False
    train = SpeechDataset(prepared, "train", TextConfig())
    model = build_model(cfg, train=train).model
    assert not any("lora_" in name for name, _ in model.named_parameters())
    assert any("q_proj" in name and p.requires_grad for name, p in model.named_parameters())


def test_lora_updates_and_checkpoint(lora_config, prepared):
    cfg = lora_config
    train = SpeechDataset(prepared, "train", TextConfig())
    asr = build_model(cfg, train=train)
    ctc = asr.model.config.model_type == "wav2vec2"
    before = {name: p.detach().clone() for name, p in asr.model.named_parameters()}
    optimizer, scheduler, _ = build_optimizer(asr.model, cfg, 1)
    trainable = {name for name, p in asr.model.named_parameters() if p.requires_grad}
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == {
        id(p) for p in asr.model.parameters() if p.requires_grad
    }
    assert all(".lora_" in name or (ctc and ".lm_head." in name) for name in trainable)
    batch = asr.training_batch(list(train))
    train_epoch(asr, [batch], optimizer, scheduler, cfg.trainer)
    changed = {n for n, p in asr.model.named_parameters() if not torch.equal(before[n], p)}
    assert changed <= trainable
    assert any("q_proj.lora_B" in n for n in changed)
    assert any("v_proj.lora_B" in n for n in changed)
    assert any(".lm_head." in n for n in changed) == ctc

    best = prepared / "best"
    asr.save(best)
    adapter = json.loads((best / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == cfg.model.model_name_or_path
    assert adapter["revision"] == asr.revision and adapter["r"] == 2
    assert (best / "adapter_model.safetensors").exists()
    assert not (best / "model.safetensors").exists()
    (prepared / "train.arrow").unlink()
    # При отдельном запуске inference настройки модели могут отличаться от обучения.
    cfg.model = ASRModelConfig(model_name_or_path="unused")
    restored = build_model(cfg, best)
    inputs, labels, targets = batch
    assert targets is None
    with torch.no_grad():
        expected = asr.model.eval()(**inputs, labels=labels).logits
        actual = restored.model.eval()(**inputs, labels=labels).logits
    torch.testing.assert_close(actual, expected)


def test_lora_training_and_evaluation(lora_config, prepared):
    from src.nodes.evaluation import evaluate_node
    from src.nodes.inference import inference_node

    cfg = lora_config
    info = json.loads((prepared / "info.json").read_text())
    report = fit(cfg, TextConfig(), info)
    assert report["architecture"] in {"WhisperForConditionalGeneration", "Wav2Vec2ForCTC"}
    assert report["config"]["model"]["lora"]["r"] == 2
    assert report["config"]["model"]["lora"]["enabled"] is True
    assert "LoRA_enable" not in report["config"]["model"]
    assert 0 < report["trainable_parameters"] < report["total_parameters"]
    assert report["benchmark"]["overall"]["n_utts"] == 1
    base = settings("local")
    training = cfg.model_dump(exclude={"model", "paths"})
    val = inference_node(report, info, base.model.model_dump(), training, cfg.paths.model_dump())
    assert evaluate_node(val, report)["overall"] == report["epochs"][0]["val"]["overall"]
    cfg.model.model_name_or_path = str(prepared / "lora/best")
    cfg.paths.output_dir = str(prepared / "zero")
    assert zero_shot(cfg, TextConfig())["val"] == report["epochs"][0]["val"]


def test_language_targets():
    rows = [
        {"text": "اهلا hello اهلا merci", "langs": "ar en ar fr"},
        {"text": "merci", "langs": "fr"},
    ]
    torch.testing.assert_close(language_targets(rows), torch.tensor([[0.5, 0.25, 0.25], [0., 0., 1.]]))
    for tags in (None, "", "ar", "ar de"):
        with pytest.raises(ValueError, match="langs.*test-id"):
            language_targets([{"utt_id": "test-id", "text": "اهلا hello", "langs": tags}])


def test_router_ignores_padding():
    router = LanguageRouter(8)
    frames = torch.randn(2, 8, 10)
    frames[1, :, :4] = frames[0, :, :4]
    logits = router(frames, torch.tensor([4, 4]))
    torch.testing.assert_close(logits[0], logits[1])


def test_blend_independent_per_utterance():
    cfg = LoRAConfig(mode="blended", r=1, alpha=2, dropout=0, target_modules=["q_proj"])
    layer = BlendedLinear(torch.nn.Linear(1, 1), cfg)
    x = torch.ones(2, 4, 1)
    layer.weights = torch.tensor([[1., 0., 0.], [0., 0.25, 0.75]])
    torch.testing.assert_close(layer(x), layer.base(x))
    with torch.no_grad():
        layer.lora_A.weight.copy_(torch.tensor([[1.], [2.], [3.]]))
        layer.lora_B.weight.copy_(torch.tensor([[4., 5., 6.]]))
    delta = layer(x) - layer.base(x)
    torch.testing.assert_close(delta, torch.tensor([8., 32.])[:, None, None].expand_as(x))
    delta[0].sum().backward()
    torch.testing.assert_close(layer.lora_B.weight.grad, torch.tensor([[8., 0., 0.]]))


def test_blend_updates_and_checkpoint(lora_config, prepared):
    cfg = lora_config
    cfg.model.lora.mode = "blended"
    train = SpeechDataset(prepared, "train", TextConfig())
    asr = build_model(cfg, train=train)
    asr.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    before = {name: p.detach().clone() for name, p in asr.model.named_parameters()}
    optimizer, scheduler, _ = build_optimizer(asr.model, cfg, 1)
    rows = sorted(train, key=lambda row: row["utt_id"])
    rows[0]["langs"] = "ar"
    rows[1]["langs"] = "fr en"
    batch = asr.training_batch(rows)
    inputs, labels, targets = batch
    logits = []
    with asr.model.language_router.register_forward_hook(lambda _, args, out: logits.append(out.detach())):
        _, stats = train_epoch(asr, [batch], optimizer, scheduler, cfg.trainer)
    ce = torch.nn.functional.cross_entropy(logits[0], targets, reduction="none")
    counts = labels.ne(-100).sum(1)
    assert stats["train_router_loss"] == pytest.approx((ce * counts).sum().item() / counts.sum().item())
    assert all(layer.weights is None for layer in asr.blend.layers)
    changed = {n for n, p in asr.model.named_parameters() if not torch.equal(before[n], p)}
    assert all(n.startswith(("language_router.", "lm_head.")) or ".lora_" in n for n in changed)
    assert any(n.startswith("language_router.") for n in changed)
    assert any(n.startswith("lm_head.") for n in changed) == (asr.model.config.model_type == "wav2vec2")
    for layer in asr.blend.layers:
        assert all(block.count_nonzero() for block in layer.lora_B.weight.chunk(3, dim=1))
    best = prepared / "best"
    asr.save(best)
    saved = torch.load(best / "blended_model.pt", weights_only=True)
    assert saved.keys() == {n for n, p in asr.model.named_parameters() if p.requires_grad}
    cfg.model = ASRModelConfig(model_name_or_path="unused")
    restored = build_model(cfg, best)
    with torch.no_grad(), asr.route(inputs), restored.route(inputs):
        expected = asr.model.eval()(**inputs, labels=labels).logits
        actual = restored.model.eval()(**inputs, labels=labels).logits
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(asr.blend.logits, restored.blend.logits)
    saved.pop("language_router.classifier.weight")
    torch.save(saved, best / "blended_model.pt")
    with pytest.raises(ValueError, match="параметров Blended LoRA"):
        build_model(cfg, best)
