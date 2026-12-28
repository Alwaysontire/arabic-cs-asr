"""Оценка запрета повторных n-грамм токенов на том же val и чекпойнте Whisper."""

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.hashing import sha256_of_file  # noqa: E402
from src.common.io import read_json, write_json  # noqa: E402
from src.config.schemas import TextConfig, TrainingConfig  # noqa: E402
from src.evaluation.error_analysis import REPEAT_THRESHOLD, longest_repeat  # noqa: E402
from src.evaluation.validation import reference_hash, score_predictions  # noqa: E402
from src.prediction.infer import predict, save_predictions  # noqa: E402
from src.text.normalize import normalize_text  # noqa: E402
from src.training.blended import LANGUAGES  # noqa: E402
from src.training.datasets import SpeechDataset  # noqa: E402
from src.training.model import WhisperASR, build_model  # noqa: E402
from src.training.run import check_output, run_metadata  # noqa: E402


def router_summary(predictions, weights):
    """Сравниваем веса с долями слов в каждой реплике только после декодирования."""
    if weights.shape != (len(predictions), len(LANGUAGES)):
        raise ValueError("Число весов роутера не совпадает с предсказаниями")
    shares = []
    for row in predictions.itertuples(index=False):
        tags = row.langs.split()
        if not tags or len(tags) != len(row.reference.split()) or set(tags).difference(LANGUAGES):
            raise ValueError("Неверная разметка языков в val")
        shares.append([tags.count(lang) / len(tags) for lang in LANGUAGES])
    target = torch.tensor(shares, dtype=torch.float64)
    weights = weights.cpu().double()

    def summary(mask):
        top = weights[mask].argmax(dim=1).bincount(minlength=len(LANGUAGES))
        return {
            "n_utts": int(mask.sum()),
            "mean_reference_share": dict(zip(LANGUAGES, target[mask].mean(0).tolist(), strict=True)),
            "mean_router_weight": dict(zip(LANGUAGES, weights[mask].mean(0).tolist(), strict=True)),
            "largest_weight_count": dict(zip(LANGUAGES, top.tolist(), strict=True)),
        }

    return {
        "overall": summary(torch.ones(len(predictions), dtype=torch.bool)),
        "by_reference_majority": {
            lang: summary(target[:, i] > 0.5)
            for i, lang in enumerate(LANGUAGES) if (target[:, i] > 0.5).any()
        },
    }


def score_fallback(run: Path, output: Path) -> dict:
    """Оценка на сохранённых гипотезах. Для выбора версии используем только исходную гипотезу."""
    parent = read_json(run / "run.json")
    variant = read_json(output / "run.json")
    if variant["parent_run_sha256"] != sha256_of_file(run / "run.json"):
        raise ValueError("Повторное декодирование выполнено для другого запуска")
    text = TextConfig(**parent["text"])

    def load(path):
        with path.open(encoding="utf-8") as file:
            frame = pd.DataFrame.from_records([json.loads(line) for line in file])
        if not frame.utt_id.is_unique or reference_hash(frame) != parent["val_reference_sha256"]:
            raise ValueError(f"В {path} изменились ID или эталоны")
        return frame.set_index("utt_id")

    original = load(run / f"val-{parent['best_epoch']}.jsonl")
    alternate = load(output / "val.jsonl")
    use_alternate = original.decoded.map(
        lambda value: longest_repeat(normalize_text(value, text.normalize).split()) >= REPEAT_THRESHOLD
    )
    original.loc[use_alternate, "decoded"] = alternate.loc[original.index[use_alternate], "decoded"]
    result = {
        "parent_run_sha256": variant["parent_run_sha256"],
        "decode": variant["decode"],
        "repeat_threshold": REPEAT_THRESHOLD,
        "n_replaced": int(use_alternate.sum()),
        **score_predictions(original.reset_index(), text),
    }
    write_json(output / "fallback.json", result)
    return result


def redecode(run: Path, output: Path, ngram_size: int) -> dict:
    parent = read_json(run / "run.json")
    if parent["mode"] != "sft" or parent["val_limit"] is not None or ngram_size < 1:
        raise ValueError("Нужны завершённый SFT на полном val и положительное значение n")
    cfg = TrainingConfig(**parent["config"])
    cfg.paths.output_dir = output.as_posix()
    cfg.evaluate_benchmark = False
    check_output(cfg)
    text = TextConfig(**parent["text"])
    val = SpeechDataset(Path(cfg.paths.data_dir), "val", text)
    if val.info != parent["val_data"]:
        raise ValueError("Выборка val отличается от исходной")
    asr = build_model(cfg, run / "best")
    if not isinstance(asr, WhisperASR) or asr.decode != parent["decode"]:
        raise ValueError("Ожидается Whisper с исходными настройками декодирования")

    # Сначала проверяем загрузку весов с исходным декодированием на первом батче.
    batch_size = cfg.trainer.eval_batch_size
    sample = Subset(val, range(min(batch_size, len(val))))
    check = predict(asr, sample, batch_size, split="control")
    epoch = parent["best_epoch"]
    with (run / f"val-{epoch}.jsonl").open(encoding="utf-8") as file:
        expected = [json.loads(file.readline()) for _ in range(len(check))]
    if check.utt_id.tolist() != [r["utt_id"] for r in expected] or check.decoded.tolist() != [
        r["decoded"] for r in expected
    ]:
        raise ValueError("Контрольный батч не воспроизводит исходные предсказания")

    asr.decode = {**asr.decode, "no_repeat_ngram_size": ngram_size}
    output.mkdir(parents=True, exist_ok=False)
    weights = []

    def observe(_module, _args, logits):
        weights.append(logits.detach().softmax(-1))

    hook = asr.model.language_router.register_forward_hook(observe) if asr.blend else nullcontext()
    with hook:
        predictions = predict(asr, val, batch_size)
    if reference_hash(predictions) != parent["val_reference_sha256"]:
        raise ValueError("Состав или эталоны val изменились")
    if asr.blend:
        write_json(output / "router.json", {
            "parent_run_sha256": sha256_of_file(run / "run.json"),
            "val_reference_sha256": parent["val_reference_sha256"],
            **router_summary(predictions, torch.cat(weights)),
        })
    save_predictions(predictions, text, output / "val.jsonl")
    report = run_metadata(cfg, text, asr, val.info, mode="redecode")
    report.update(
        parent_run_sha256=sha256_of_file(run / "run.json"),
        best_epoch=epoch,
        control_size=len(check),
        val_reference_sha256=parent["val_reference_sha256"],
        val=score_predictions(predictions, text),
    )
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Каталог SFT с best/ и run.json")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    parser.add_argument("--no-repeat-ngram-size", type=int, required=True, help="Длина n-граммы в токенах")
    args = parser.parse_args()
    result = redecode(args.run, args.output, args.no_repeat_ngram_size)
    print(json.dumps(result["val"]["overall"], indent=2))
    print("При длинных повторах", score_fallback(args.run, args.output)["overall"])


if __name__ == "__main__":
    main()
