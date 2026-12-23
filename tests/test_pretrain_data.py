import json
from hashlib import sha256

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from src.training.pretrain_data import load_audio_splits


def _manifest(root, rows):
    path = root / "audio.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def records(tmp_path):
    sf.write(tmp_path / "long.wav", np.arange(32001, dtype="<i2"), 16000)
    stereo = np.tile([0.75, -0.25], (4000, 1))
    sf.write(tmp_path / "clip.flac", stereo, 8000)
    return [
        dict(utt_id="a", group="one", split="train", audio_filepath="long.wav"),
        dict(utt_id="b", group="two", split="val", audio_filepath=str(tmp_path / "clip.flac")),
    ]


def test_streamed_chunks(tmp_path, records, monkeypatch):
    reads = []
    read = sf.SoundFile.read

    def track(file, frames=-1, **kwargs):
        reads.append(frames)
        return read(file, frames, **kwargs)

    monkeypatch.setattr(sf.SoundFile, "read", track)
    splits = load_audio_splits(_manifest(tmp_path, records), None, 16000)
    assert not reads
    train = splits["train"]
    assert train.info == {"n": 3, "recordings": 1, "hours": pytest.approx(32001 / 16000 / 3600)}
    chunks = [item["audio"] for item in train]
    assert all(320 <= n <= 16000 for n in reads)
    np.testing.assert_array_equal(np.concatenate(chunks), np.arange(32001) / 32768)
    clip = splits["val"][0]
    assert clip["utt_id"] == "b" and clip["audio"].dtype == np.float32
    assert clip["audio"].shape == (8000,)
    expected = resample_poly(np.full(4000, 0.25, dtype=np.float32), 2, 1)
    np.testing.assert_array_equal(clip["audio"], np.rint(expected * 32768) / 32768)


@pytest.mark.parametrize("override", [
    {"split": "benchmark"}, {"split": "test"}, {"source_split": "test"},
    {"source_split": "external_benchmark"}, {"split": "train", "source_split": "dev"},
    {"utt_id": "a"}, {"group": "one"}, {"group": " "}, {"audio_filepath": "./long.wav"},
    {"audio_filepath": "missing.wav"},
])
def test_manifest_errors_include_line_number(tmp_path, records, override):
    records[1].update(override)
    with pytest.raises(ValueError, match="audio.jsonl:2:"):
        load_audio_splits(_manifest(tmp_path, records), None, 16000)


@pytest.mark.parametrize("frames", [0, 100])
def test_no_short_or_empty_audio(tmp_path, records, frames):
    sf.write(tmp_path / "long.wav", np.zeros(frames), 16000)
    with pytest.raises(ValueError, match="20 мс"):
        load_audio_splits(_manifest(tmp_path, records), None, 16000)


def test_no_automatic_split(tmp_path, records):
    with pytest.raises(ValueError, match="пустой сплит val"):
        load_audio_splits(_manifest(tmp_path, records[:1]), None, 16000)


def test_same_file_under_different_names(tmp_path, records):
    duplicate = tmp_path / "duplicate.wav"
    duplicate.hardlink_to(tmp_path / "long.wav")
    records[1]["audio_filepath"] = duplicate.name
    with pytest.raises(ValueError, match="audio.jsonl:2:"):
        load_audio_splits(_manifest(tmp_path, records), None, 16000)


def test_exclude_frozen_holdouts(tmp_path, records, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "v1"
    root.mkdir()
    for split in ("val", "benchmark"):
        item = dict(
            id=f"from-{split}", group=f"group-{split}", audio_path=f"{split}.wav",
            original_audio_path=f"old-{split}.wav",
            pcm16k_sha256=sha256(np.arange(32001, dtype="<i2").tobytes()).hexdigest(),
        )
        (root / f"{split}.jsonl").write_text(json.dumps(item) + "\n")
    for conflict in (
        {"utt_id": "from-val"}, {"group": "group-benchmark"},
        {"audio_filepath": "benchmark.wav"}, {"audio_filepath": "old-val.wav"},
    ):
        manifest = _manifest(tmp_path, [records[0] | conflict, records[1]])
        with pytest.raises(ValueError, match="val/benchmark v1"):
            load_audio_splits(manifest, root, 48000)
    splits = load_audio_splits(_manifest(tmp_path, records), root, 48000)
    with pytest.raises(ValueError, match="audio.jsonl:1 .*PCM"):
        splits["train"][0]
    (root / "SHA256SUMS").write_text("0" * 64 + "  val.jsonl\n")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        load_audio_splits(_manifest(tmp_path, records), root, 48000)


def test_v1_fingerprint_after_resampling(tmp_path, records):
    raw = np.arange(4000, dtype="<i2")
    sf.write(tmp_path / "long.wav", raw, 8000)
    samples = resample_poly(raw.astype(np.float32) / 32768, 2, 1)
    digest = sha256(np.rint(samples * 32768).astype("<i2").tobytes()).hexdigest()
    row = dict(id="heldout", group="external", audio_path="heldout.wav", pcm16k_sha256=digest)
    for split in ("val", "benchmark"):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
    train = load_audio_splits(_manifest(tmp_path, records), tmp_path, 16000)["train"]
    with pytest.raises(ValueError, match="PCM"):
        train[0]
