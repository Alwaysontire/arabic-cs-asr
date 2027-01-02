import json

import pandas as pd
import pytest

from scripts.compare_groups import indexed, load_run, paired, v4_groups
from src.common.hashing import sha256_of_file
from src.common.io import read_json, write_json
from src.config.schemas import TextConfig
from src.evaluation.error_analysis import analyze, compare, rescored_zero_shot
from src.evaluation.validation import reference_hash, score_predictions


@pytest.fixture
def saved(tmp_path):
    text = TextConfig(langid={"latin_backend": "heuristic"})
    df = pd.DataFrame([
        dict(utt_id="001", source="cs", reference="انا laptop", langs="ar en", decoded="انا لاب توب"),
        dict(utt_id="002", source="cs", reference="test هنا bonjour", langs="en ar fr", decoded="TEST هنا"),
        dict(utt_id="003", source="ar", reference="لا", langs="ar", decoded=" ".join(["لا"] * 10)),
    ])
    scores = score_predictions(df, text)
    for row in [scores["overall"], *scores["by_source"].values()]:
        del row["cer_foreign"]  # Старый отчёт остаётся пригодным для пересчёта.
    report = {
        "mode": "zero_shot", "val_data": {"n": len(df), "sha256": "audio"},
        "val_reference_sha256": reference_hash(df), "val": scores,
        "metrics_sha256": "old", "text": text.model_dump(), "decode": {"language": "ar"},
    }
    write_json(tmp_path / "run.json", report)
    df.to_json(tmp_path / "val.jsonl", orient="records", lines=True, force_ascii=False)
    return tmp_path, report, df


def test_analysis_matches_legacy_report_and_keeps_raw_data(saved):
    directory, report, _ = saved
    with pytest.raises(ValueError, match="analyze_errors"):
        rescored_zero_shot(directory, report)
    result = analyze(directory)
    source = result["breakdown"]["by_source"]["cs"]
    assert source["foreign_to_arabic"] == source["foreign_deleted"] == source["foreign_correct"] == 1
    assert result["breakdown"]["overall"]["insertions_in_repeat_utts"] == 9
    assert result["scores"]["overall"]["cer_foreign"] == 14 / 17
    assert result["scores"]["by_source"]["ar"]["cer_foreign"] is None
    assert read_json(directory / "run.json") == report
    assert read_json(directory / "errors/val.json") == result
    assert rescored_zero_shot(directory, report)["val"] == result["scores"]
    rows = (directory / "errors/val.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(rows[0])["utt_id"] == "001"
    assert json.loads(rows[1])["foreign_spans"][1]["hypothesis"] == ""
    with (directory / "val.jsonl").open("a", encoding="utf-8") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="Устаревший"):
        rescored_zero_shot(directory, report)


def test_paired_groups_keep_recordings_and_corpora_together(saved):
    directory, report, df = saved
    _, before = load_run(directory)
    retry = directory / "retry"
    fixed = df.assign(decoded=df.reference)
    variant = {
        **report, "mode": "redecode", "parent_run_sha256": sha256_of_file(directory / "run.json"),
        "decode": {**report["decode"], "no_repeat_ngram_size": 4},
        "val": score_predictions(fixed, TextConfig(**report["text"])),
    }
    write_json(retry / "run.json", variant)
    fixed.to_json(retry / "val.jsonl", orient="records", lines=True, force_ascii=False)
    _, after = load_run(directory, retry)
    # Две первые гипотезы тоже можно исправить, но только в третьей есть 10 повторов.
    groups = {k: {"group": r["source"]} for k, r in before.items()}
    result = paired(before, after, groups)
    assert result["groups"] == {"ar": 1, "cs": 1}
    assert result["utterance_word_error_counts"] == {"equal": 2, "better": 1}
    # Девять лишних слов на шесть эталонных. В каждом корпусе по одной группе.
    assert result["delta_percentage_points"]["wer"] == {"delta": -150.0, "p025": -150.0, "p975": -150.0}
    assert result["delta_percentage_points"]["cs_recall"]["delta"] == 0
    assert result["delta_percentage_points"]["cer_foreign"]["delta"] == 0
    assert paired(after, before, groups)["delta_percentage_points"]["wer"]["delta"] == 150
    with pytest.raises(ValueError, match="ID"):
        paired(before, after, {})
    with pytest.raises(ValueError, match="корпусу"):
        paired(before, after, {k: {"group": "shared"} for k in before})
    write_json(retry / "run.json", {**variant, "parent_run_sha256": "wrong"})
    with pytest.raises(ValueError, match="Чекпойнт"):
        load_run(directory, retry)


def test_group_resampling_handles_draws_without_foreign_words(saved):
    directory, _, _ = saved
    _, rows = load_run(directory)
    before = {k: {**v, "source": "mixed"} for k, v in rows.items()}
    after = {**before, "003": {**before["003"], "I": 0}}
    groups = {k: {"group": int(k == "003")} for k in rows}
    result = paired(before, after, groups)
    # Обе группы могут быть выбраны дважды. Во второй нет иностранных слов.
    metrics = result["delta_percentage_points"]
    assert metrics["wer"] == {"delta": -150.0, "p025": -900.0, "p975": 0.0}
    for metric in ("cs_recall", "cer_foreign"):
        assert 0 < metrics[metric]["n_defined"] < result["samples"]
        assert metrics[metric]["p025"] == metrics[metric]["p975"] == 0


def test_group_manifest_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "manifest.jsonl"
    path.write_text('{"id":"a","group":"x"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Повтор id"):
        indexed(path, "id")


def test_v4_groups_follow_recording_ids():
    rows = {
        "S01-C03-R01_000100-000200": {"source": "ArzEn"},
        "talk@1.2-3.4": {"source": "TEDxTN"},
        "talk@3.4-5.0": {"source": "TEDxTN"},
        "speakerS01-ZAEBUC-R02_005-007": {"source": "ZAEBUC-Spoken"},
        "speakerI01-ZAEBUC-R02_008-010": {"source": "ZAEBUC-Spoken"},
        "23_44_9": {"source": "TunSwitchCS"},
        "100_02:18_xyz.wav": {"source": "TunSwitchTO"},
    }
    assert [r["group"] for r in v4_groups(rows).values()] == [
        "ArzEn/C03-R01", "TEDxTN/talk", "TEDxTN/talk", "ZAEBUC-Spoken/ZAEBUC-R02",
        "ZAEBUC-Spoken/ZAEBUC-R02", "TunSwitchCS/23", "TunSwitchTO/100_02_18_xyz",
    ]
    with pytest.raises(ValueError, match="формат ID"):
        v4_groups({"unknown": {"source": "TEDxTN"}})


def test_best_epoch_and_benchmark(saved):
    directory, report, df = saved
    report.update(mode="sft", best_epoch=2, epochs=[{}, {"val": report["val"]}])
    (directory / "val.jsonl").rename(directory / "val-2.jsonl")
    report["benchmark"] = {
        **report["val"], "best_epoch": 2, "data": {"n": len(df), "sha256": "bench"},
        "reference_sha256": reference_hash(df),
    }
    write_json(directory / "run.json", report)
    (directory / "predictions").mkdir()
    df.to_parquet(directory / "predictions/benchmark.parquet", index=False)
    val = analyze(directory)
    bench = analyze(directory, "benchmark")
    assert val["scores"] == bench["scores"]
    assert bench["data_sha256"] == "bench"
    with pytest.raises(ValueError, match="split"):
        compare(val, bench)
    assert compare(bench, bench)["overall"]["wer"] == 0
    assert "cer_foreign" not in compare(bench, bench)["by_source"]["ar"]
    for field in ("data_sha256", "reference_sha256", "text", "decode", "metrics_sha256"):
        with pytest.raises(ValueError, match=field):
            compare(bench, {**bench, field: "changed"})


@pytest.mark.parametrize("field,value", [
    ("utt_id", "002"), ("reference", "other"), ("decoded", "other"), ("langs", "ar"),
])
def test_bad_predictions_are_rejected(saved, field, value):
    directory, report, df = saved
    df.loc[0, field] = value
    if field == "langs":
        report["val_reference_sha256"] = reference_hash(df)
        write_json(directory / "run.json", report)
    df.to_json(directory / "val.jsonl", orient="records", lines=True, force_ascii=False)
    with pytest.raises(ValueError):
        analyze(directory)
    assert not (directory / "errors/val.json").exists()
