"""Последовательный запуск и сравнение экспериментов Whisper."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments import Plan, check_inputs, comparison, completed, launch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "experiments/whisper.yml")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", nargs="+", metavar="ID", help="Проверить данные и устройство без запуска")
    action.add_argument("--run", nargs="+", metavar="ID", help="Выполнить выбранные эксперименты по порядку YAML")
    action.add_argument("--all", action="store_true", help="Выполнить весь план")
    action.add_argument("--report", action="store_true", help="Обновить CSV без запуска")
    parser.add_argument("--keep-going", action="store_true", help="Продолжить независимые запуски после ошибки")
    args = parser.parse_args()
    try:
        plan = Plan.model_validate(OmegaConf.to_container(OmegaConf.load(args.plan)))
        selected = plan.select(args.check or args.run)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    os.chdir(ROOT)
    csv_path = Path("runs/experiments") / f"{args.plan.stem}.csv"
    if args.report:
        comparison(plan, csv_path)
        print(csv_path)
        return 0
    if not (args.check or args.run or args.all):
        for exp in selected:
            print(exp.id, exp.name, exp.mode, exp.encoder or plan.model)
        return 0

    failed = []
    for exp in selected:
        try:
            print(f"{exp.id} {exp.name} ({exp.mode})", flush=True)
            if completed(plan, exp) is not None:
                print(f"{exp.id} уже завершён")
            else:
                check_inputs(plan, exp)
                if not args.check:
                    launch(plan, exp)
                    if completed(plan, exp) is None:
                        raise RuntimeError(f"Нет результата в {exp.output}")
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"{exp.id} ERROR: {exc}", file=sys.stderr)
            failed.append(exp.id)
            if not args.keep_going:
                break
        finally:
            if not args.check:
                comparison(plan, csv_path)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
