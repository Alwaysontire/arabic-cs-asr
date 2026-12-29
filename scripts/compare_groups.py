"""Парное сравнение на val с повторной выборкой групп записей внутри каждого корпуса."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.hashing import sha256_of_file, stable_dict_hash  # noqa: E402
from src.common.io import read_json, write_json  # noqa: E402
from src.evaluation.error_analysis import REPEAT_THRESHOLD, analyze, compare  # noqa: E402

METRICS = ("wer", "cer_foreign", "cs_recall")
SAMPLES = 10_000
SEED = 42


def v4_groups(rows):
    """В архиве v4 нет манифеста групп. Восстанавливаем запись или выступление из ID."""
    patterns = {
        "ArzEn": r"S\d+-(C\d+-R\d+)_\d+-\d+",
        "TEDxTN": r"(.+)@\d+(?:\.\d+)?-\d+(?:\.\d+)?",
        "ZAEBUC-Spoken": r"speaker[IS]\d+-(ZAEBUC-R\d+)_\d+-\d+",
        "TunSwitchCS": r"(\d+)_\d+_\d+",
        "TunSwitchTO": r"(.+)\.wav",
    }
    groups = {}
    for uid, row in rows.items():
        source = row["source"]
        if source not in patterns or not (match := re.fullmatch(patterns[source], uid)):
            raise ValueError(f"Неизвестный формат ID v4 в корпусе {source}")
        group = match[1].replace(":", "_") if source == "TunSwitchTO" else match[1]
        groups[uid] = {"group": f"{source}/{group}"}
    return groups


def indexed(path, key):
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row[key] in rows:
                raise ValueError(f"Повтор {key} в {path}")
            rows[row[key]] = row
    return rows


def load_run(run, retry=None):
    report = analyze(run)
    rows = indexed(run / "errors/val.jsonl", "utt_id")
    if retry is not None:
        variant = read_json(retry / "run.json")
        if variant.get("parent_run_sha256") != report["run_sha256"]:
            raise ValueError(f"Чекпойнт повторного декодирования в {retry} не соответствует {run}")
        alternate = analyze(retry)
        if alternate["decode"] != {**report["decode"], "no_repeat_ngram_size": 4}:
            raise ValueError("Для повторного декодирования нужен no_repeat_ngram_size=4")
        # Все настройки, кроме явно проверенного запрета повторов, должны совпасть.
        compare(report, {**alternate, "decode": report["decode"]})
        other = indexed(retry / "errors/val.jsonl", "utt_id")
        rows = {k: other[k] if r["repeat_utts"] else r for k, r in rows.items()}
    return report, rows


def counts(row):
    """Числитель и знаменатель каждой метрики до суммирования по группам."""
    spans = row["foreign_spans"]
    foreign = sum(row[k] for k in (
        "foreign_correct", "foreign_deleted", "foreign_to_latin", "foreign_to_arabic", "foreign_to_other",
    ))
    return [
        [row["S"] + row["D"] + row["I"], row["C"] + row["S"] + row["D"]],
        [sum(s["char_errors"] for s in spans), sum(len(s["reference"]) for s in spans)],
        [row["foreign_correct"], foreign],
    ]


def deltas(totals):
    # Считаем отношение сумм, чтобы длинные реплики сохраняли свой вес.
    num, den = totals[..., 0], totals[..., 1]
    rates = np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)
    return (rates[..., 1, :] - rates[..., 0, :]) * 100


def paired(first, second, groups):
    if not first or first.keys() != second.keys() or first.keys() != groups.keys():
        raise ValueError("ID в предсказаниях и манифесте групп должны совпадать")
    shape = (2, len(METRICS), 2)
    corpora = defaultdict(dict)
    sources = {}
    changed = Counter()
    for uid in sorted(first):
        left, right = first[uid], second[uid]
        source, group = left["source"], groups[uid]["group"]
        if group is None or group == "" or sources.setdefault(group, source) != source:
            raise ValueError("Каждая группа должна относиться к одному корпусу")
        if left["reference"] != right["reference"] or source != right["source"]:
            raise ValueError("Разные эталоны или корпуса")
        pair = np.array([counts(left), counts(right)], dtype=np.int64)
        if not np.array_equal(pair[0, :, 1], pair[1, :, 1]):
            raise ValueError("Разные знаменатели метрик")
        if group not in corpora[source]:
            corpora[source][group] = np.zeros(shape, dtype=np.int64)
        corpora[source][group] += pair
        change = pair[1, 0, 0] - pair[0, 0, 0]
        changed["better" if change < 0 else "worse" if change > 0 else "equal"] += 1

    rng = np.random.default_rng(SEED)
    totals = np.zeros(shape, dtype=np.int64)
    draws = np.zeros((SAMPLES, *shape), dtype=np.int64)
    for source in sorted(corpora):
        values = np.stack(list(corpora[source].values()))
        totals += values.sum(axis=0)
        # Одни и те же группы в каждом из двух запусков.
        for start in range(0, SAMPLES, 100):
            batch = draws[start:start + 100]
            index = rng.integers(len(values), size=(len(batch), len(values)))
            batch += values[index].sum(axis=1)

    estimates = {}
    boot = deltas(draws)
    for i, (metric, diff) in enumerate(zip(METRICS, deltas(totals), strict=True)):
        defined = boot[np.isfinite(boot[:, i]), i]
        if len(defined):
            low, high = np.percentile(defined, [2.5, 97.5])
            estimates[metric] = {"delta": diff, "p025": low, "p975": high}
            if len(defined) < SAMPLES:
                estimates[metric]["n_defined"] = len(defined)
        else:
            estimates[metric] = None
    return {
        "samples": SAMPLES, "seed": SEED,
        "groups": {s: len(corpora[s]) for s in sorted(corpora)},
        "utterance_word_error_counts": dict(changed),
        "delta_percentage_points": estimates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    grouping = parser.add_mutually_exclusive_group()
    grouping.add_argument("--groups", type=Path, default=Path("data/unlabeled/holdouts/val.jsonl"))
    grouping.add_argument("--v4-groups", action="store_true", help="Получить группы из ID реплик val v4")
    parser.add_argument(
        "--retry", type=Path, nargs=2,
        help="Каталоги redecode для выборочной замены гипотез с повторами в первом и втором запуске",
    )
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    retry_a, retry_b = opt.retry or (None, None)
    a, left = load_run(opt.first, retry_a)
    b, right = load_run(opt.second, retry_b)
    compare(a, b)
    if opt.v4_groups:
        if read_json(opt.first / "run.json")["val_data"].get("snapshot") != "v4":
            parser.error("--v4-groups применим только к val v4")
        groups = v4_groups(left)
        provenance = {"group_source": "v4_utt_id", "group_mapping_sha256": stable_dict_hash(groups)}
    else:
        groups = indexed(opt.groups, "id")
        provenance = {"group_manifest_sha256": sha256_of_file(opt.groups)}
    result = {
        "runs": [opt.first.name, opt.second.name],
        "val_reference_sha256": a["reference_sha256"],
        **provenance,
        **paired(left, right, groups),
    }
    if opt.retry:
        result["retry"] = {"repeat_threshold": REPEAT_THRESHOLD, "no_repeat_ngram_size": 4}
    write_json(opt.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
