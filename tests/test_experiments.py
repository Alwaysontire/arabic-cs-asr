import csv
import subprocess
import sys

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

import src.experiments as runner
from scripts import run_experiments as cli
from src.common.io import read_json, write_json
from src.experiments import Plan, check_inputs, comparison, completed, launch, parameters
from src.nodes.training import zero_shot_node
from src.pipeline_registry import register_pipelines


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    return Plan.model_validate(OmegaConf.to_container(OmegaConf.load("experiments/whisper.yml")))


@pytest.mark.parametrize("changes", [
    {"name": "../bad"}, {"name": "ENCODER_01"}, {"id": "E01"},
    {"encoder": "E03"}, {"mode": "unknown"}, {"unexpected": True},
])
def test_bad_plan(plan, changes):
    raw = plan.model_dump()
    raw["experiments"][1].update(changes)
    with pytest.raises(ValidationError):
        Plan.model_validate(raw)


def test_matrix_and_checkpoint_dependency(plan):
    assert [e.id for e in plan.select(["E03", "E02"])] == ["E02", "E03"]
    with pytest.raises(ValueError, match="E08"):
        plan.select(["E08"])
    parent = plan.experiments[0]
    with pytest.raises(ValueError, match="E01"):
        check_inputs(plan, plan.experiments[2])
    for exp in plan.experiments[1:]:
        p = parameters(plan, exp)
        assert p["model"]["model_name_or_path"] == (
            (parent.output / "best").as_posix() if exp.encoder else plan.model
        )
        assert p["model"]["revision"] == plan.revision
        assert p["training"]["evaluate_benchmark"] is False
        assert p["training"]["trainer"]["seed"] == plan.seed
        if exp.pipeline == "training":
            assert p["model"]["lora"]["mode"] == exp.mode
            assert p["model"]["lora"]["enabled"]
            assert p["training"]["optimizer"]["learning_rate"] == 1e-4


def test_v4_is_separate_and_starts_from_original(plan):
    new = Plan.model_validate(OmegaConf.to_container(OmegaConf.load("experiments/whisper-v4.yml")))
    assert parameters(plan, plan.experiments[1])["paths"]["data_dir"] == "data/processed/baseline"
    with pytest.raises(ValueError, match="SHA-256"):
        plan.cache.check("val", {"sha256": new.cache.val_sha256})
    assert not {e.name for e in plan.experiments}.intersection(e.name for e in new.experiments)
    for exp in new.experiments:
        params = parameters(new, exp)
        assert params["paths"]["data_dir"] == "data/processed/baseline-v4"
        assert params["model"]["model_name_or_path"] == plan.model
        assert params["training"]["evaluate_benchmark"] is False
    with pytest.raises(ValueError, match="SHA-256"):
        new.cache.check("val", {"sha256": new.cache.train_sha256})


def test_v4_replication_changes_only_training_seed_and_output():
    first = Plan.model_validate(OmegaConf.to_container(OmegaConf.load("experiments/whisper-v4.yml")))
    repeat = Plan.model_validate(OmegaConf.to_container(OmegaConf.load("experiments/whisper-v4-seed43.yml")))
    assert first.cache == repeat.cache
    assert (first.seed, repeat.seed) == (42, 43)
    for a, b in zip(first.select(["E09", "E10"]), repeat.select(["E11", "E12"]), strict=True):
        assert a.mode == b.mode and a.output != b.output
        expected = parameters(first, a)
        expected["training"]["trainer"]["seed"] = repeat.seed
        expected["paths"]["output_dir"] = b.output.as_posix()
        assert parameters(repeat, b) == expected


def test_training_batch_preserves_effective_batch_and_does_not_change_zero_shot(plan):
    baseline = plan.model_copy(update={"training_batch": None})
    for exp in plan.experiments:
        if exp.pipeline != "training":
            assert plan.overrides(exp) == baseline.overrides(exp)
            continue
        trainer = parameters(plan, exp)["training"]["trainer"]
        assert trainer["batch_size"] == trainer["gradient_accumulation_steps"] == 4
        assert trainer["gradient_checkpointing"] is False
        old = parameters(baseline, exp)["training"]["trainer"]
        assert old["batch_size"] * old["gradient_accumulation_steps"] == 16
        assert trainer["eval_batch_size"] == old["eval_batch_size"]
    raw = plan.model_dump()
    raw["training_batch"]["batch_size"] = 0
    with pytest.raises(ValidationError, match="batch_size"):
        Plan.model_validate(raw)


def test_launch_isolated(plan, monkeypatch):
    monkeypatch.setenv("RUN_ID", "old")
    monkeypatch.setenv("MLFLOW_RUN_ID", "old")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    exp = plan.experiments[1]
    launch(plan, exp)
    args, kw = calls[0]
    assert "--pipeline=zero_shot" in args
    assert "training.evaluate_benchmark=false" in args[-1]
    assert kw["check"] and kw["env"]["RUN_NAME"] == exp.name
    assert not {"RUN_ID", "MLFLOW_RUN_ID"}.intersection(kw["env"])


def test_zero_shot_and_report(plan, prepared, local_whisper, monkeypatch):
    assert register_pipelines()["zero_shot"].outputs() == {"train_artifact"}
    exp = plan.experiments[1]
    plan.model = str(local_whisper)
    plan.cache.val_sha256 = read_json(prepared / "info.json")["val"]["sha256"]
    params = parameters(plan, exp)
    params["training"]["device"] = "cpu"
    params["paths"]["data_dir"] = str(prepared)
    monkeypatch.setattr(runner, "parameters", lambda *_: params)
    (prepared / "train.arrow").unlink()
    (prepared / "benchmark.arrow").unlink()
    check_inputs(plan, exp)
    report = zero_shot_node(**{key: params[key] for key in ("model", "training", "paths", "text")})
    path = exp.output / "run.json"
    assert not path.exists()
    write_json(path, report)
    assert completed(plan, exp) == read_json(path)
    output = prepared / "summary.csv"
    comparison(plan, output)
    with output.open(encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["id"] == "E02"]
    assert [r["source"] for r in rows] == ["overall", "fixture"]
    assert rows[0]["val_reference_sha256"] == report["val_reference_sha256"]
    assert float(rows[0]["wer"]) == report["val"]["overall"]["wer"]
    assert float(rows[0]["cer_foreign"]) == report["val"]["overall"]["cer_foreign"]
    assert rows[0]["data_dir"] == str(prepared)
    report["val_limit"] = 1
    write_json(path, report)
    with pytest.raises(ValueError, match="E02"):
        completed(plan, exp)


def test_no_overwrite(plan):
    exp = plan.experiments[0]
    exp.output.mkdir(parents=True)
    with pytest.raises(ValueError, match="незавершённый"):
        completed(plan, exp)


def test_comparison_uses_selected_epoch(plan, tmp_path, monkeypatch):
    pretrain, _, _, lora, *_ = plan.experiments
    scores = [{"val": {"overall": {"wer": wer}, "by_source": {}}} for wer in (0.25, 0.32)]
    reports = {
        pretrain.id: {"best_epoch": 3, "best_val_l1": 0.19},
        lora.id: {
            "mode": "sft", "best_epoch": 1, "epochs": scores,
            "config": {"paths": {"data_dir": "cache"}}, "train_data": {"sha256": "train"},
            "val_data": {"sha256": "audio"}, "val_reference_sha256": "refs",
        },
    }
    monkeypatch.setattr(runner, "completed", lambda _, exp: reports.get(exp.id))
    path = tmp_path / "report.csv"
    comparison(plan, path)
    with path.open(encoding="utf-8") as file:
        rows = {r["id"]: r for r in csv.DictReader(file)}
    assert rows["E01"]["val_l1"] == "0.19" and not rows["E01"]["wer"]
    assert rows["E02"]["status"] == "pending"
    assert rows["E04"]["wer"] == "0.25"
    assert rows["E04"]["train_sha256"] == "train"


def test_check_never_launches_or_writes(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--check", "E02"])
    monkeypatch.setattr(cli, "completed", lambda *_: None)
    monkeypatch.setattr(cli, "launch", lambda *_: pytest.fail("unexpected launch"))
    monkeypatch.setattr(cli, "comparison", lambda *_: pytest.fail("unexpected write"))
    checked = []
    monkeypatch.setattr(cli, "check_inputs", lambda _, exp: checked.append(exp.id))
    assert cli.main() == 0
    assert checked == ["E02"]


def test_keep_going_skips_finished_and_returns_failure(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--run", "E02", "E04", "E06", "--keep-going"])
    seen = []
    monkeypatch.setattr(cli, "completed", lambda _, exp: {} if exp.id == "E02" or exp.id in seen else None)
    monkeypatch.setattr(cli, "check_inputs", lambda *_: None)
    monkeypatch.setattr(cli, "comparison", lambda *_: None)

    def fake_launch(_, exp):
        seen.append(exp.id)
        if exp.id == "E04":
            raise subprocess.CalledProcessError(1, ["kedro"])

    monkeypatch.setattr(cli, "launch", fake_launch)
    assert cli.main() == 1
    assert seen == ["E04", "E06"]
