import pytest
import torch

from src.common.io import read_json
from src.config.schemas import ASRModelConfig, TextConfig, TrainingConfig
from src.evaluation.benchmark import evaluate_best
from src.nodes.evaluation import evaluate_node
from src.nodes.inference import inference_node
from src.prediction.infer import predict
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS
from src.training.datasets import SpeechDataset
from src.training.model import build_model
from src.training.run import fit, zero_shot


@pytest.mark.parametrize("base", ["local_whisper", "local_encoder"])
def test_blended_pipeline(request, prepared, base):
    model = {
        "model_name_or_path": str(request.getfixturevalue(base)),
        "lora": {"enabled": True, "mode": "blended", "r": 2},
    }
    loader = CONFIG_LOADER_CLASS(conf_source="conf", runtime_params={"model": model}, **CONFIG_LOADER_ARGS)
    params = loader["parameters"]
    output = prepared / "blended"
    cfg = TrainingConfig(
        model=params["model"],
        paths={"data_dir": str(prepared), "output_dir": str(output)},
        **params["training"],
    )
    cfg.device = "cpu"
    cfg.trainer.epochs = 1
    cfg.trainer.router_loss_weight = 0.3
    text = TextConfig()
    info = read_json(prepared / "info.json")
    report = fit(cfg, text, info)
    epoch = report["epochs"][0]
    assert report["config"]["model"]["lora"]["mode"] == "blended"
    assert 0 < report["trainable_parameters"] < report["total_parameters"]
    assert epoch["train_router_loss"] > 0
    assert epoch["train_loss"] == pytest.approx(epoch["train_asr_loss"] + 0.3 * epoch["train_router_loss"])
    best = output / "best"
    assert (best / "blended_config.json").is_file() and (best / "blended_model.pt").is_file()
    saved = read_json(best / "blended_config.json")["model"]
    assert saved["lora"]["enabled"] is True and "LoRA_enable" not in saved
    assert not (best / "model.safetensors").exists()
    assert report["benchmark"] == read_json(output / "metrics/benchmark.json")

    # Отдельный запуск получает архитектуру и словарь из best/, без доступа к train.
    (prepared / "train.arrow").unlink()
    cfg.model = ASRModelConfig(model_name_or_path=str(prepared))
    training = cfg.model_dump(exclude={"model", "paths"})
    val = inference_node(report, info, cfg.model.model_dump(), training, cfg.paths.model_dump())
    assert evaluate_node(val, report)["overall"] == epoch["val"]["overall"]
    benchmark = SpeechDataset(prepared, "benchmark", text)
    assert evaluate_best(cfg, text, benchmark, report) == report["benchmark"]

    asr = build_model(cfg, best)
    row = SpeechDataset(prepared, "val", text)[0]
    rows = [row, dict(row, text="bonjour", langs="fr")]
    logits = []
    with asr.model.language_router.register_forward_hook(lambda _, args, out: logits.append(out)):
        decoded = predict(asr, rows, batch_size=2).decoded.tolist()
    assert len(logits) == 1
    torch.testing.assert_close(logits[0][0], logits[0][1])
    assert decoded[0] == decoded[1]
    cfg.model.model_name_or_path = str(best)
    cfg.paths.output_dir = str(prepared / "zero")
    assert zero_shot(cfg, text)["val"] == epoch["val"]
