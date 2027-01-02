"""Повторное декодирование и контроль смеси Blended LoRA на том же val и чекпойнте Whisper."""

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
from src.training.blended import LANGUAGES, language_targets  # noqa: E402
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


def repeat_mask(predictions, text):
    return predictions.decoded.map(
        lambda value: longest_repeat(normalize_text(value, text.normalize).split()) >= REPEAT_THRESHOLD
    )


def score_fallback(run: Path, output: Path) -> dict:
    """Оценка на сохранённых гипотезах. Для выбора версии используем только исходную гипотезу."""
    parent = read_json(run / "run.json")
    variant = read_json(output / "run.json")
    if variant["parent_run_sha256"] != sha256_of_file(run / "run.json"):
        raise ValueError("Повторное декодирование выполнено для другого запуска")
    if "no_repeat_ngram_size" not in variant["decode"] or "routing" in variant:
        raise ValueError("Для замены нужен полный проход с запретом повторов и исходной маршрутизацией")
    text = TextConfig(**parent["text"])

    def load(path):
        with path.open(encoding="utf-8") as file:
            frame = pd.DataFrame.from_records([json.loads(line) for line in file])
        if not frame.utt_id.is_unique or reference_hash(frame) != parent["val_reference_sha256"]:
            raise ValueError(f"В {path} изменились ID или эталоны")
        return frame.set_index("utt_id")

    original = load(run / f"val-{parent['best_epoch']}.jsonl")
    alternate = load(output / "val.jsonl")
    use_alternate = repeat_mask(original, text)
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


def train_mixture(rows, tokenizer):
    """Минимум суммарной CE роутера среди постоянных смесей при весах из train_epoch."""
    ids = tokenizer([row["text"] for row in rows], add_special_tokens=True, truncation=False).input_ids
    # WhisperCollator исключает стартовый токен, но сохраняет EOS.
    lengths = torch.tensor([len(seq) - 1 for seq in ids], dtype=torch.float64)
    if not len(rows) or len(lengths) != len(rows) or (lengths <= 0).any():
        raise ValueError("Неверные длины целей Whisper в train")
    totals = (language_targets(rows).double() * lengths[:, None]).sum(0)
    return totals / totals.sum()


def retry_batches(asr, val, batch_size, original, text, ngram_size):
    """Состав и порядок каждого батча влияют на округление при генерации в BF16."""
    if not original.utt_id.is_unique or original.utt_id.tolist() != val.table["utt_id"].to_pylist():
        raise ValueError("Порядок или состав реплик val изменился")
    mask = repeat_mask(original, text)
    starts = sorted({i // batch_size * batch_size for i, retry in enumerate(mask) if retry})
    indices = [i for start in starts for i in range(start, min(start + batch_size, len(val)))]
    merged = original.copy()
    if indices:
        decode = asr.decode
        try:
            asr.decode = {**decode, "no_repeat_ngram_size": ngram_size}
            alternate = predict(asr, Subset(val, indices), batch_size, split="retry")
        finally:
            asr.decode = decode
        if alternate.utt_id.tolist() != original.utt_id.iloc[indices].tolist():
            raise ValueError("Неверные ID при повторном декодировании")
        merged.loc[mask, "decoded"] = original.loc[mask, "utt_id"].map(alternate.set_index("utt_id").decoded)
    return merged, {"n_replaced": int(mask.sum()), "n_decoded": len(indices), "n_batches": len(starts)}


def save_evaluation(output, report, predictions, text):
    if reference_hash(predictions) != report["val_reference_sha256"]:
        raise ValueError("Состав или эталоны val изменились")
    result = {**report, "val": score_predictions(predictions, text)}
    output.mkdir(parents=True, exist_ok=False)
    save_predictions(predictions, text, output / "val.jsonl")
    write_json(output / "run.json", result)
    return result


def load_checkpoint(run, output, mode):
    parent = read_json(run / "run.json")
    if parent["mode"] != "sft" or parent["val_limit"] is not None:
        raise ValueError("Нужен завершённый SFT на полном val")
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
    if mode == "fixed" and not asr.blend:
        raise ValueError("Фиксированная смесь применима только к Blended LoRA")

    # Сначала проверяем загрузку весов с исходным декодированием на первом батче.
    batch_size = cfg.trainer.eval_batch_size
    sample = Subset(val, range(min(batch_size, len(val))))
    check = predict(asr, sample, batch_size, split="control")
    epoch = parent["best_epoch"]
    with (run / f"val-{epoch}.jsonl").open(encoding="utf-8") as file:
        original = pd.DataFrame.from_records([json.loads(line) for line in file])
    expected = original.iloc[:len(sample)]
    if check.utt_id.tolist() != expected.utt_id.tolist() or check.decoded.tolist() != expected.decoded.tolist():
        raise ValueError("Контрольный батч не воспроизводит исходные предсказания")
    if mode == "selective" and (
        reference_hash(original) != parent["val_reference_sha256"]
        or score_predictions(original, text) != parent["epochs"][epoch - 1]["val"]
    ):
        raise ValueError("Предсказания val не соответствуют лучшей эпохе")

    report = run_metadata(cfg, text, asr, val.info, mode="redecode")
    report.update(
        parent_run_sha256=sha256_of_file(run / "run.json"),
        best_epoch=epoch,
        control_size=len(check),
        val_reference_sha256=parent["val_reference_sha256"],
    )
    if mode == "fixed":
        train = SpeechDataset(Path(cfg.paths.data_dir), "train", text)
        if train.info != parent["train_data"] or parent["train_selection"]["n"] != len(train):
            raise ValueError("Для смеси нужен тот же полный train, что при обучении")
        rows = train.table.select(["utt_id", "text", "langs"]).to_pylist()
        mixture = train_mixture(rows, asr.processor.tokenizer)
        report["routing"] = {
            "mode": "fixed_train_token_weighted",
            "train_sha256": train.info["sha256"],
            "weights": dict(zip(LANGUAGES, mixture.tolist(), strict=True)),
        }
    return asr, val, batch_size, text, original, report


def redecode(run: Path, output: Path, ngram_size: int, *, mode="full") -> dict:
    if mode not in ("full", "selective", "fixed") or ngram_size < 1:
        raise ValueError("Нужны режим full, selective или fixed и положительное значение n")
    retry_output = output.with_name(output.name + "_retry") if mode == "fixed" else output
    if mode == "fixed" and retry_output.exists():
        raise FileExistsError(retry_output)
    asr, val, batch_size, text, original, report = load_checkpoint(run, output, mode)
    fixed_logits = None
    if mode == "fixed":
        values = [report["routing"]["weights"][lang] for lang in LANGUAGES]
        fixed_logits = torch.tensor(values, device=asr.model.device).log()
    elif mode == "full":
        asr.decode = {**asr.decode, "no_repeat_ngram_size": ngram_size}
        report["decode"] = asr.decode

    weights = []

    def observe(_module, _args, logits):
        if weights is not None:
            weights.append(logits.detach().softmax(-1))
        if fixed_logits is not None:
            return fixed_logits.to(logits).expand_as(logits)

    hook = nullcontext()
    if asr.blend and mode != "selective":
        hook = asr.model.language_router.register_forward_hook(observe)
    with hook:
        if mode != "selective":
            original = predict(asr, val, batch_size)
            primary = save_evaluation(output, report, original, text)
            if asr.blend:
                # Сохраняем исходные веса до подстановки константы.
                write_json(output / "router.json", {
                    "parent_run_sha256": report["parent_run_sha256"],
                    "val_reference_sha256": report["val_reference_sha256"],
                    **router_summary(original, torch.cat(weights)),
                })
                weights = None
            if mode == "full":
                return primary
            report["parent_run_sha256"] = sha256_of_file(output / "run.json")
            config = report["config"]
            report["config"] = {
                **config, "paths": {**config["paths"], "output_dir": retry_output.as_posix()}
            }
        merged, counts = retry_batches(asr, val, batch_size, original, text, ngram_size)
    report["decode"] = {
        **asr.decode, "retry": {"repeat_threshold": REPEAT_THRESHOLD, "no_repeat_ngram_size": ngram_size}
    }
    report["retry_counts"] = counts
    retry = save_evaluation(retry_output, report, merged, text)
    return primary if mode == "fixed" else retry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Каталог SFT с best/ и run.json")
    parser.add_argument("--output", type=Path, required=True, help="Новый каталог результатов")
    parser.add_argument("--no-repeat-ngram-size", type=int, required=True, help="Длина n-граммы в токенах")
    parser.add_argument(
        "--mode", choices=("full", "selective", "fixed"), default="full",
        help="full для всех, selective только при повторах, fixed для контроля смеси и записи <output>_retry",
    )
    args = parser.parse_args()
    result = redecode(args.run, args.output, args.no_repeat_ngram_size, mode=args.mode)
    print(json.dumps(result["val"]["overall"], indent=2))
    if args.mode == "full":
        print("При длинных повторах", score_fallback(args.run, args.output)["overall"])
    elif args.mode == "fixed":
        retry = read_json(args.output.with_name(args.output.name + "_retry") / "run.json")
        print("При длинных повторах", retry["val"]["overall"])


if __name__ == "__main__":
    main()
