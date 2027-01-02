"""Разбор ошибок одного запуска и сравнение двух запусков на одной выборке."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.error_analysis import analyze, compare  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Каталог с run.json")
    parser.add_argument("--split", choices=("val", "benchmark"), default="val")
    parser.add_argument("--compare", type=Path, help="Второй запуск для расчёта разницы с первым")
    args = parser.parse_args()
    reports = []
    try:
        for directory in (args.run, args.compare):
            if directory is None:
                continue
            result = analyze(directory, args.split)
            reports.append(result)
            scores = result["scores"]["overall"]
            print(directory / f"errors/{args.split}.json")
            for key in ("wer", "cer", "cer_foreign", "cs_recall"):
                print(key, "—" if scores[key] is None else f"{scores[key]:.2%}")
        if args.compare:
            diff = compare(*reports)
            print("Второй запуск минус первый, п. п.")
            for source, values in [("overall", diff["overall"]), *diff["by_source"].items()]:
                print(source, *(f"{k}={v * 100:+.2f}" for k, v in values.items()))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
