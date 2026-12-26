"""Проверка и разбор сохранённых предсказаний без загрузки модели или аудио."""

import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import pandas as pd

from src.common.hashing import sha256_of_file
from src.common.io import read_json, write_json
from src.common.paths import atomic_write
from src.config.schemas import TextConfig
from src.evaluation import metrics
from src.evaluation.validation import reference_hash, score_predictions
from src.text.langid import FOREIGN, script_of
from src.text.normalize import normalize_text

REPEAT_THRESHOLD = 10


def longest_repeat(words: list[str]) -> int:
    """Максимальное число повторений одного слова подряд в нормализованной гипотезе."""
    return max((sum(1 for _ in group) for _, group in groupby(words)), default=0)


def _inputs(directory: Path, report: dict, split: str):
    if split == "benchmark":
        scores = report.get("benchmark") or read_json(directory / "metrics/benchmark.json")
        if scores["best_epoch"] != report["best_epoch"]:
            raise ValueError("Эпоха benchmark не совпадает с выбранной эпохой")
        path = directory / "predictions/benchmark.parquet"
        return path, scores["data"], scores["reference_sha256"], scores
    if split != "val" or report.get("val_limit") is not None:
        raise ValueError("Нужна полная выборка val или benchmark")
    if report["mode"] in ("zero_shot", "redecode"):
        path, scores = directory / "val.jsonl", report["val"]
    else:
        epoch = report["best_epoch"]
        path = directory / f"val-{epoch}.jsonl"
        scores = report["epochs"][epoch - 1]["val"]
    return path, report["val_data"], report["val_reference_sha256"], scores


def _check_scores(recorded: dict, current: dict):
    """Все старые показатели должны воспроизводиться, в том числе по корпусам."""
    if recorded["by_source"].keys() != current["by_source"].keys():
        raise ValueError("Не совпадают корпуса")

    def check(old, new):
        for key, value in old.items():
            if key not in new or new[key] != value:
                raise ValueError(f"Не воспроизведена метрика {key}. Проверьте предсказания и run.json")

    check(recorded["overall"], current["overall"])
    for source, values in recorded["by_source"].items():
        check(values, current["by_source"][source])


def _diagnose(row, text: TextConfig):
    hyp = normalize_text(row.decoded, text.normalize)
    ref_w, hyp_w, langs = row.reference.split(), hyp.split(), row.langs.split()
    ops = metrics.align_words(ref_w, hyp_w)
    counts = Counter(
        C=0, S=0, D=0, I=0, foreign_correct=0, foreign_deleted=0,
        foreign_to_arabic=0, foreign_to_latin=0, foreign_to_other=0,
    )
    for op, ri, hi in ops:
        counts[op] += 1
        if ri is not None and langs[ri] in FOREIGN:
            if op == "S":
                counts[f"foreign_to_{script_of(hyp_w[hi])}"] += 1
            else:
                counts["foreign_correct" if op == "C" else "foreign_deleted"] += 1

    repeat = longest_repeat(hyp_w)
    counts["repeat_utts"] = int(repeat >= REPEAT_THRESHOLD)
    counts["insertions_in_repeat_utts"] = counts["I"] if counts["repeat_utts"] else 0
    detail = {
        "utt_id": row.utt_id, "source": row.source,
        "reference": row.reference, "hypothesis": hyp,
        "max_word_repeat": repeat, **counts,
        "foreign_spans": [
            {"reference": ref, "hypothesis": pred, "char_errors": metrics.edit_distance(ref, pred)}
            for ref, pred in metrics.foreign_spans(ref_w, hyp_w, langs, ops)
        ],
    }
    return counts, detail


def analyze(directory: Path, split: str = "val") -> dict:
    run = directory / "run.json"
    report = read_json(run)
    path, data, ref_hash, recorded = _inputs(directory, report, split)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        with path.open(encoding="utf-8") as file:
            df = pd.DataFrame.from_records([json.loads(line) for line in file])
    if df.empty or len(df) != data["n"] or not df["utt_id"].is_unique:
        raise ValueError("Неверное число реплик или повтор utt_id")
    if df[["utt_id", "source", "reference", "langs", "decoded"]].isna().any().any():
        raise ValueError("Пропуски в предсказаниях")
    if reference_hash(df) != ref_hash:
        raise ValueError("Изменились ID, эталоны, языки или корпуса")
    for row in df.itertuples(index=False):
        langs = row.langs.split()
        if len(langs) != len(row.reference.split()) or set(langs) - {"ar", *FOREIGN}:
            raise ValueError(f"Неверная разметка langs для {row.utt_id}")

    text = TextConfig(**report["text"])
    scores = score_predictions(df, text)
    _check_scores(recorded, scores)
    total = Counter()
    sources = defaultdict(Counter)
    with atomic_write(directory / f"errors/{split}.jsonl", mode="w", encoding="utf-8") as file:
        for row in df.itertuples(index=False):
            counts, detail = _diagnose(row, text)
            sources[row.source].update(counts)
            total.update(counts)
            file.write(json.dumps(detail, ensure_ascii=False) + "\n")
    result = {
        "split": split, "data_sha256": data["sha256"], "reference_sha256": ref_hash,
        "run_sha256": sha256_of_file(run), "predictions_sha256": sha256_of_file(path),
        "metrics_sha256": sha256_of_file(Path(metrics.__file__)),
        "text": report["text"], "decode": report["decode"],
        "scores": scores,
        "repeat_threshold": REPEAT_THRESHOLD,
        "breakdown": {"overall": total, "by_source": dict(sources)},
    }
    write_json(directory / f"errors/{split}.json", result)
    return result


def rescored_zero_shot(directory: Path, report: dict) -> dict:
    """У zero-shot нет выбора эпохи. Берём новые метрики только после проверки исходного запуска."""
    path = directory / "errors/val.json"
    if not path.is_file():
        raise ValueError(f"Изменились метрики. Выполните scripts/analyze_errors.py {directory}")
    saved = read_json(path)
    if (
        report["mode"] != "zero_shot"
        or saved["split"] != "val"
        or saved["data_sha256"] != report["val_data"]["sha256"]
        or saved["reference_sha256"] != report["val_reference_sha256"]
        or saved["run_sha256"] != sha256_of_file(directory / "run.json")
        or saved["predictions_sha256"] != sha256_of_file(directory / "val.jsonl")
        or saved["metrics_sha256"] != sha256_of_file(Path(metrics.__file__))
    ):
        raise ValueError(f"Устаревший отчёт {path}")
    _check_scores(report["val"], saved["scores"])
    return {**report, "val": saved["scores"], "metrics_sha256": saved["metrics_sha256"]}


def compare(before: dict, after: dict) -> dict:
    """Изменения метрик для одинаковых данных и настроек оценки."""
    for key in ("split", "data_sha256", "reference_sha256", "text", "decode", "metrics_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"Сравнение невозможно, различается {key}")

    def delta(a, b):
        return {k: b[k] - a[k] for k in ("wer", "cer", "cer_foreign", "cs_recall")
                if a[k] is not None and b[k] is not None}

    a, b = before["scores"], after["scores"]
    return {
        "overall": delta(a["overall"], b["overall"]),
        "by_source": {name: delta(v, b["by_source"][name]) for name, v in a["by_source"].items()},
    }
