import json
from pathlib import Path

import pytest

from src.config.schemas import TextConfig
from src.nodes.data_processing import build_asr_dataset_node


def test_manifest_rejects_conflicting_transcripts(tmp_path):
    path = tmp_path / "manifest.jsonl"
    rows = [{"audio": "same.wav", "duration": 1.0, "text": text} for text in ["one", "two"]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    source = {
        "kind": "manifest",
        "path": str(path),
        "splits": {"train": path.name},
        "column_map": {"audio": "audio", "text": "text", "duration": "duration"},
    }
    with pytest.raises(ValueError, match="utt_id"):
        build_asr_dataset_node({"sources": {"demo": source}}, {})


def test_json_manifest_accepts_array(tmp_path):
    from src.data.sources import _read_manifest

    rows = [{"audio": "a.wav", "text": "a"}, {"audio": "b.wav", "text": "b"}]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows, indent=2))
    assert _read_manifest(path).to_dict("records") == rows


def test_hf_cache_does_not_reuse_replaced_recording(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from src.config.schemas import DataSourceConfig
    from src.data import sources

    class Dataset(list):
        def cast_column(self, *args):
            return self

    rows = Dataset([{"audio": {"bytes": b"first"}, "text": "a"}])
    fake = SimpleNamespace(Audio=lambda **kwargs: None, load_dataset=lambda *args, **kwargs: rows)
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setattr(sources, "decode_audio_bytes", lambda data: data)
    monkeypatch.setattr(sources, "duration_sec", lambda path: 1.0)

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    monkeypatch.setattr(sources, "write_wav", write)
    cfg = DataSourceConfig(name="fixture", kind="hf", path="fixture", splits={"train": "train"})
    first = sources.load_source(cfg, tmp_path).iloc[0]
    rows[0] = {"audio": {"bytes": b"replacement"}, "text": "b"}
    second = sources.load_source(cfg, tmp_path).iloc[0]
    assert Path(second.audio_path).read_bytes() == b"replacement"
    assert Path(first.audio_path).read_bytes() == b"first"


@pytest.mark.parametrize("column", ["utt_id", "pcm16k_sha256"])
def test_train_val_overlap_rejected_before_writing(examples, prepared, tmp_path_factory, column):
    from src.training.data import prepare_baseline

    tmp_path = tmp_path_factory.mktemp("overlap")
    examples.loc[2, column] = examples.loc[0, column]
    with pytest.raises(ValueError, match=column):
        prepare_baseline(examples, tmp_path, TextConfig())
    assert not list(tmp_path.glob("*.arrow"))


def test_wrong_cache_size_rejected(prepared):
    from src.training.datasets import SpeechDataset

    info = json.loads((prepared / "info.json").read_text())
    info["train"]["n"] += 1
    with pytest.raises(ValueError, match="train"):
        SpeechDataset(prepared, "train", TextConfig(), info)
