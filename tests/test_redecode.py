from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest
import torch

from scripts.redecode import redecode, retry_batches, router_summary, score_fallback, train_mixture
from src.common.hashing import sha256_of_file
from src.common.io import read_json, write_json
from src.config.schemas import TextConfig, TrainingConfig
from src.evaluation.error_analysis import analyze
from src.evaluation.validation import reference_hash
from src.training.blended import BlendedLinear
from src.training.run import fit


@pytest.mark.parametrize("mode", ["standard", "blended"])
def test_redecode_reloads_best_and_keeps_reference_and_original_run(prepared, local_whisper, mode):
    source, output = prepared / "source", prepared / "repeat"
    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper), "lora": {"enabled": True, "mode": mode}},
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
    if mode == "blended":
        weights = read_json(output / "router.json")
        assert weights["parent_run_sha256"] == sha256_of_file(source / "run.json")
        assert weights["overall"]["n_utts"] == 1
        assert sum(weights["overall"]["mean_router_weight"].values()) == pytest.approx(1.0)
    else:
        assert not (output / "router.json").exists()
    assert result["decode"] == {**parent["decode"], "no_repeat_ngram_size": 4}
    assert result["val_reference_sha256"] == parent["val_reference_sha256"]
    assert analyze(output)["scores"] == result["val"]
    fallback = score_fallback(source, output)
    assert fallback["overall"]["n_utts"] == 1
    selective = redecode(source, prepared / "selective", 4, mode="selective")
    assert selective["val"]["overall"] == fallback["overall"]
    assert selective["retry_counts"]["n_replaced"] == fallback["n_replaced"]
    assert selective["parent_run_sha256"] == sha256_of_file(source / "run.json")
    assert selective["decode"]["retry"] == {"repeat_threshold": 10, "no_repeat_ngram_size": 4}
    assert analyze(prepared / "selective")["scores"] == selective["val"]
    if mode == "standard":
        with pytest.raises(ValueError, match="Blended"):
            redecode(source, prepared / "fixed", 4, mode="fixed")
    assert (source / "run.json").read_bytes() == original
    with pytest.raises(FileExistsError):
        redecode(source, output, 4)
    parent["val_data"]["sha256"] = "different"
    write_json(source / "run.json", parent)
    with pytest.raises(ValueError, match="val"):
        redecode(source, prepared / "other", 4)


def test_retry_preserves_original_batches_and_only_replaces_triggered_rows(monkeypatch):
    class Dataset:
        table = pa.table({"utt_id": list("abcdefg")})

        def __len__(self):
            return len(self.table)

    val = Dataset()
    asr = SimpleNamespace(decode={"num_beams": 1})
    decoded = ["ok", "B! " * 10, "b " * 10, "a " * 9, "ok", "ok", "a " * 10]
    original = pd.DataFrame({"utt_id": list("abcdefg"), "decoded": decoded})
    calls = []

    def fake_predict(model, subset, batch_size, *, split):
        assert model.decode == {"num_beams": 1, "no_repeat_ngram_size": 4}
        assert batch_size == 3 and split == "retry"
        calls.append(list(subset.indices))
        return pd.DataFrame({"utt_id": list("abcg"), "decoded": ["new"] * 4})

    monkeypatch.setattr("scripts.redecode.predict", fake_predict)
    merged, counts = retry_batches(asr, val, 3, original, TextConfig(), 4)
    assert counts == {"n_replaced": 3, "n_decoded": 4, "n_batches": 2}
    assert calls == [[0, 1, 2, 6]]
    assert merged.decoded.tolist() == ["ok", "new", "new", "a " * 9, "ok", "ok", "new"]
    assert original.decoded.tolist() == decoded
    assert asr.decode == {"num_beams": 1}
    unchanged, counts = retry_batches(asr, val, 3, merged, TextConfig(), 4)
    assert unchanged.equals(merged) and counts["n_decoded"] == 0 and len(calls) == 1
    with pytest.raises(ValueError, match="Порядок"):
        retry_batches(asr, val, 3, original.iloc[::-1], TextConfig(), 4)


def test_mixture_uses_token_counts_without_decoder_start():
    rows = [{"text": "a", "langs": "ar"}, {"text": "a b", "langs": "en fr"}]

    def tokenize(texts, **kwargs):
        return SimpleNamespace(input_ids=[[1, 2, 3], [1, 2, 3, 4, 5]])

    assert train_mixture(rows, tokenize).tolist() == pytest.approx([1 / 3] * 3)


def test_fixed_mixture_overrides_router_for_validation_and_uses_train_only(prepared, local_whisper, monkeypatch):
    source, output = prepared / "source", prepared / "fixed"
    cfg = TrainingConfig(
        model={"model_name_or_path": str(local_whisper), "lora": {"enabled": True, "mode": "blended"}},
        device="cpu",
        paths={"data_dir": str(prepared), "output_dir": str(source)},
        trainer={"epochs": 1},
        evaluate_benchmark=False,
    )
    (prepared / "benchmark.arrow").unlink()
    parent = fit(cfg, TextConfig(), read_json(prepared / "info.json"))
    write_json(source / "run.json", parent)
    observed = []
    forward = BlendedLinear.forward

    def capture(layer, x):
        observed.append(layer.weights[0].tolist())
        return forward(layer, x)

    monkeypatch.setattr(BlendedLinear, "forward", capture)
    fixed = redecode(source, output, 4, mode="fixed")
    assert fixed == read_json(output / "run.json")
    assert fixed["routing"]["weights"] == {"ar": 0.0, "en": 1.0, "fr": 0.0}
    assert fixed["routing"]["train_sha256"] == parent["train_data"]["sha256"]
    assert fixed["decode"] == parent["decode"]
    assert observed[0] != observed[-1] == [0.0, 1.0, 0.0]
    assert analyze(output)["scores"] == fixed["val"]
    retry = read_json(prepared / "fixed_retry/run.json")
    assert retry["routing"] == fixed["routing"]
    assert retry["parent_run_sha256"] == sha256_of_file(output / "run.json")
    assert analyze(prepared / "fixed_retry")["scores"] == retry["val"]
    with pytest.raises(FileExistsError):
        redecode(source, output, 4, mode="fixed")
    parent["train_data"]["sha256"] = "changed"
    write_json(source / "run.json", parent)
    with pytest.raises(ValueError, match="train"):
        redecode(source, prepared / "other", 4, mode="fixed")


def test_router_reports_fractional_weights_and_strict_majorities():
    df = pd.DataFrame([
        dict(reference="a b c", langs="ar fr fr"),
        dict(reference="a d", langs="ar en"),
    ])
    weights = torch.tensor([[0.7, 0.1, 0.2], [0.2, 0.7, 0.1]])
    result = router_summary(df, weights)
    assert result["overall"]["largest_weight_count"] == {"ar": 1, "en": 1, "fr": 0}
    assert result["overall"]["mean_reference_share"]["fr"] == pytest.approx(1 / 3)
    assert list(result["by_reference_majority"]) == ["fr"]
    assert result["by_reference_majority"]["fr"]["mean_router_weight"]["fr"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="весов"):
        router_summary(df, weights[:1])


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
