"""Проверка кэша ASR и пересечений по полному PCM без распознавания речи."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.hashing import sha256_of_file  # noqa: E402
from src.common.io import read_json, write_json  # noqa: E402
from src.config.schemas import TextConfig  # noqa: E402
from src.text.langid import FOREIGN  # noqa: E402
from src.training.datasets import SpeechDataset  # noqa: E402

SPLITS = ("train", "val", "benchmark")


def inspect_cache(directory: Path):
    info = read_json(directory / "info.json")
    text = TextConfig(**info["text"])
    ids, clips, summary = set(), {}, {}
    for split in SPLITS:
        dataset = SpeechDataset(directory, split, text, info)
        clips[split] = {}
        sources = Counter()
        table = dataset.table
        columns = ["utt_id", "pcm16k_sha256", "source", "text", "langs"]
        for i, row in enumerate(table.select(columns).to_pylist()):
            uid, digest = row["utt_id"], row["pcm16k_sha256"]
            langs = row["langs"].split()
            if not langs or len(langs) != len(row["text"].split()) or set(langs) - {"ar", *FOREIGN}:
                raise ValueError(f"{split} {uid}: неверная разметка langs")
            if hashlib.sha256(table["pcm"][i].as_buffer()).hexdigest() != digest:
                raise ValueError(f"{split} {uid}: несовпадение PCM")
            if uid in ids or digest in clips[split]:
                raise ValueError(f"{split} {uid}: повтор ID или PCM")
            ids.add(uid)
            clips[split][digest] = (row["text"], row["langs"], row["source"])
            sources[row["source"]] += 1
        summary[split] = {**dataset.info, "by_source": dict(sorted(sources.items()))}
    for left, right in combinations(SPLITS, 2):
        if clips[left].keys() & clips[right].keys():
            raise ValueError(f"Повтор PCM в {left} и {right}")
    return summary, clips


def audit(directory: Path, previous: Path | None = None, pretrain: Path | None = None):
    summary, clips = inspect_cache(directory)
    result = {"current": summary}
    if previous:
        result["previous"], old = inspect_cache(previous)
        result["shared_pcm"] = {}
        for split, rows in clips.items():
            matches = {}
            for name, prior in old.items():
                shared = rows.keys() & prior.keys()
                sources = Counter(rows[k][2] for k in shared)
                matches[name] = {
                    "n": len(shared),
                    "by_source": dict(sorted(sources.items())),
                    "changed_text_or_langs": sum(rows[k][:2] != prior[k][:2] for k in shared),
                }
            result["shared_pcm"][split] = matches
    if pretrain:
        hashes = {"train": set(), "val": set()}
        with pretrain.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                hashes[row["split"]].add(row["pcm16k_sha256"])
        result["pretrain_manifest_sha256"] = sha256_of_file(pretrain)
        result["shared_pcm_with_pretrain"] = {
            split: {name: len(rows.keys() & digests) for name, digests in hashes.items()}
            for split, rows in clips.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previous", type=Path, help="Предыдущий кэш ASR")
    parser.add_argument("--pretrain", type=Path, help="Манифест JSONL с pcm16k_sha256")
    parser.add_argument("--output", type=Path, help="Сохранить сводку без аудио и транскрипций")
    args = parser.parse_args()
    result = audit(args.directory, args.previous, args.pretrain)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
