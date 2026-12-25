import json

import pytest

from scripts.audit_splits import audit
from src.common.io import read_json, write_json


def test_audit_counts_matches_without_transcripts(prepared, examples):
    manifest = prepared / "pretrain.jsonl"
    manifest.write_text(json.dumps({"split": "train", "pcm16k_sha256": examples.loc[2, "pcm16k_sha256"]}))
    result = audit(prepared, prepared, manifest)
    assert result["current"]["val"]["by_source"] == {"fixture": 1}
    shared = result["shared_pcm"]["train"]
    assert shared["train"] == {"n": 2, "by_source": {"fixture": 2}, "changed_text_or_langs": 0}
    assert shared["val"]["n"] == shared["benchmark"]["n"] == 0
    assert result["shared_pcm_with_pretrain"]["val"]["train"] == 1
    assert examples.loc[2, "text"] not in json.dumps(result, ensure_ascii=False)


def test_audit_rejects_cross_split_duplicates(prepared):
    info = read_json(prepared / "info.json")
    info["benchmark"] = info["val"]
    write_json(prepared / "info.json", info)
    (prepared / "benchmark.arrow").write_bytes((prepared / "val.arrow").read_bytes())
    with pytest.raises(ValueError, match="повтор"):
        audit(prepared)
