import pandas as pd
import pytest

from scripts.redecode import redecode, score_fallback
from src.common.hashing import sha256_of_file
from src.common.io import read_json, write_json
from src.config.schemas import TextConfig, TrainingConfig
from src.evaluation.error_analysis import analyze
from src.evaluation.validation import reference_hash
from src.training.run import fit


def test_redecode_reloads_best_and_keeps_reference_and_original_run(prepared, local_whisper):
    source, output = prepared / "source", prepared / "repeat"
    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper), "lora": {"enabled": True}},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(source)},
        trainer={"epochs": 1},
        evaluate_benchmark=False,
    )
    (prepared / "benchmark.arrow").unlink()
    parent = fit(cfg, TextConfig(), read_json(prepared / "info.json"))
    write_json(source / "run.json", parent)
    original = (source / "run.json").read_bytes()
    result = redecode(source, output, 4)
    assert result["control_size"] == 1
    assert result["decode"] == {**parent["decode"], "no_repeat_ngram_size": 4}
    assert result["val_reference_sha256"] == parent["val_reference_sha256"]
    assert analyze(output)["scores"] == result["val"]
    assert score_fallback(source, output)["overall"]["n_utts"] == 1
    assert (source / "run.json").read_bytes() == original
    with pytest.raises(FileExistsError):
        redecode(source, output, 4)
    parent["val_data"]["sha256"] = "different"
    write_json(source / "run.json", parent)
    with pytest.raises(ValueError, match="val"):
        redecode(source, prepared / "other", 4)


def test_fallback_uses_original_repetitions_and_matches_by_id(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    original = pd.DataFrame([
        dict(utt_id="01", source="fixture", reference="a", langs="en", decoded=" ".join(["b"] * 10)),
        dict(utt_id="02", source="fixture", reference="c", langs="en", decoded="d"),
    ])
    write_json(source / "run.json", {
        "text": TextConfig().model_dump(), "best_epoch": 2, "val_reference_sha256": reference_hash(original),
    })
    write_json(output / "run.json", {
        "parent_run_sha256": sha256_of_file(source / "run.json"), "decode": {"no_repeat_ngram_size": 4},
    })
    original.to_json(source / "val-2.jsonl", orient="records", lines=True)
    alternate = original.assign(decoded=["a", "c"]).iloc[::-1]
    alternate.to_json(output / "val.jsonl", orient="records", lines=True)
    # Вторая альтернатива тоже идеальна, но в исходной гипотезе нет повторов.
    result = score_fallback(source, output)
    assert result["n_replaced"] == 1
    assert result["overall"]["wer"] == 0.5
    alternate.iloc[:1].to_json(output / "val.jsonl", orient="records", lines=True)
    with pytest.raises(ValueError, match="эталоны"):
        score_fallback(source, output)
