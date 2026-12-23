"""Оценить исходную модель ASR на val с теми же настройками, что и при SFT."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config.schemas import TextConfig, TrainingConfig  # noqa: E402
from src.settings import CONFIG_LOADER_ARGS, CONFIG_LOADER_CLASS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="HF ID или локальный каталог модели ASR")
    parser.add_argument("--revision", help="Ревизия модели в Hugging Face")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--limit", type=int, help="Оценить только первые N реплик val для проверки запуска")
    parser.add_argument("--output", required=True, help="Новая директория для отчёта и предсказаний")
    args = parser.parse_args()
    params = CONFIG_LOADER_CLASS(conf_source=str(ROOT / "conf"), **CONFIG_LOADER_ARGS)["parameters"]
    model = params["model"]
    training = params["training"]
    if args.model is not None and args.model != model["model_name_or_path"]:
        model = {"model_name_or_path": args.model}
    if args.revision is not None:
        model["revision"] = args.revision
    if args.device is not None:
        training["device"] = args.device
    if args.batch_size is not None:
        training["trainer"]["eval_batch_size"] = args.batch_size
    params["paths"]["output_dir"] = args.output
    cfg = TrainingConfig(model=model, paths=params["paths"], **training)
    from src.training.run import zero_shot

    result = zero_shot(cfg, TextConfig(**params["text"]), limit=args.limit)
    print(json.dumps(result["val"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
