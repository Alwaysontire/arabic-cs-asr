import io
import json
from hashlib import sha256
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from src.data.audio import checked_pcm16k, duration_sec, load_audio
from src.data.contract import split_validation
from src.data.frozen import iter_audio, load_frozen
from src.nodes.data_processing import build_asr_dataset_node


def _write(root, rows):
    sums = []
    for split in ("train", "val", "benchmark"):
        path = root / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows if r["split"] == split))
        sums.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    (root / "SHA256SUMS").write_text("".join(sums))


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("splits/v1")
    root.mkdir(parents=True)
    rows = []
    clips = []
    packed = []
    for i, (split, original, text) in enumerate(
        [
            ("train", "train", "[HES]"),
            ("train", "train", "انا [HUM] في البيت بالليل دلوقتي"),
            ("val", "dev", "اهلا there"),
            ("benchmark", "test", "[unclear] اهلا <Overlapping spe5ech>"),
        ]
    ):
        pcm = np.full(1600, 100 * (i + 1), dtype="<i2")
        row = dict(
            id=f"u{i}",
            group=f"g{i}",
            dedup_group=f"d{i}",
            split=split,
            source_split=original,
            text=text,
            ref_sha256=sha256(text.encode()).hexdigest(),
            text_mixed_script=True,
            pcm16k_sha256=sha256(pcm.tobytes()).hexdigest(),
            duration_s=0.1,
            source="ArzEn" if i < 3 else "SCC",
            label_provenance="human_reference",
        )
        if i in (0, 2):
            start = len(clips) / 10
            row.update(audio_path="long.wav", start_s=start, end_s=start + 0.1)
            clips.append(pcm)
        else:
            buf = io.BytesIO()
            sf.write(buf, pcm, 16000, format="WAV")
            row.update(
                audio_path="packed.parquet",
                parquet_row=len(packed),
                audio_column="audio",
                recording_start_s=20.0,
                recording_end_s=20.1,
            )
            packed.append({"bytes": buf.getvalue()})
        rows.append(row)
    sf.write("long.wav", np.concatenate(clips), 16000)
    pq.write_table(pa.table({"audio": packed}), "packed.parquet", row_group_size=1)
    _write(root, rows)
    return root, rows


def test_snapshot_roundtrip(snapshot):
    root, rows = snapshot
    df, stats = build_asr_dataset_node({"frozen_dir": str(root), "val_fraction": 0.8}, {})
    assert df.utt_id.tolist() == [r["id"] for r in rows]
    assert df.split.tolist() == ["train", "train", "val", "benchmark"]
    assert df.raw_text.tolist() == [r["text"] for r in rows]
    assert df.sft_eligible.tolist() == [False, True, False, False]
    assert df.text.tolist() == ["", "انا في البيت بالليل دلوقتي", "اهلا there", "اهلا"]
    assert df.n_switches.tolist() == [0, 0, 1, 0]
    assert sum(r["cs_hours"] for r in stats["by_split"]) == pytest.approx(0.1 / 3600)
    df.to_parquet("dataset.parquet")
    saved = pd.read_parquet("dataset.parquet")
    audio = dict(iter_audio(saved))
    for i in range(4):
        clip = audio[f"u{i}"]
        assert clip.dtype == np.float32 and clip.shape == (1600,)
        assert np.all(clip == (i + 1) * 100 / 32768)


def test_prepare_baseline_uses_frozen_splits(snapshot):
    from src.nodes.baseline import prepare_node

    root, _ = snapshot
    data = {"frozen_dir": str(root), "val_fraction": 0.8}
    df, _ = build_asr_dataset_node(data, {})
    paths = {"data_dir": "packed", "output_dir": "unused"}
    info = prepare_node(df, data, {}, paths)

    assert info["train"]["excluded"] == 1
    for split, uid in (("train", "u1"), ("val", "u2"), ("benchmark", "u3")):
        with pa.ipc.open_file(f"packed/{split}.arrow") as reader:
            assert reader.read_all()["utt_id"].to_pylist() == [uid]
    assert info["benchmark"]["excluded"] == 0
    with pytest.raises(AssertionError):
        prepare_node(df[df.split != "benchmark"], data, {}, paths)


@pytest.mark.parametrize(
    "key,value",
    [
        ("group", "g0"),
        ("id", "u0"),
        ("dedup_group", "d0"),
        ("label_provenance", "weak"),
        ("source_split", "train"),
        ("text", "changed"),
        ("parquet_row", -1),
        ("start_s", 0.5),
    ],
)
def test_bad_row(snapshot, key, value):
    root, rows = snapshot
    rows[-1][key] = value
    _write(root, rows)
    with pytest.raises(ValueError):
        load_frozen(root)


def test_manifest_checksum(snapshot):
    root, _ = snapshot
    (root / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        load_frozen(root)


def test_audio_mismatch(snapshot):
    root, rows = snapshot
    rows[0]["pcm16k_sha256"] = "0" * 64
    _write(root, rows)
    with pytest.raises(ValueError, match="pcm16k_sha256"):
        build_asr_dataset_node({"frozen_dir": str(root)}, {})


def test_rounding_correction_requires_both_hashes(monkeypatch):
    original = np.array([3, 10, 4], dtype="<i2")
    decoded = np.array([3, 9, 5], dtype="<i2")
    expected = sha256(original.tobytes()).hexdigest()
    digest = sha256(decoded.tobytes()).hexdigest()
    monkeypatch.setattr("src.data.audio._v1_pcm_deltas", lambda: {digest: [[1, 1], [2, -1]]})
    wave = decoded.astype(np.float32) / 32768
    np.testing.assert_array_equal(checked_pcm16k(wave, 16000, expected), original / 32768)
    with pytest.raises(ValueError, match="pcm16k_sha256"):
        checked_pcm16k(wave, 16000, "0" * 64)
    wave[0] = 0
    with pytest.raises(ValueError, match="pcm16k_sha256"):
        checked_pcm16k(wave, 16000, expected)


def test_small_source_keeps_train():
    df = pd.DataFrame({"source": ["demo"], "split": ["train"], "speaker": [None]})
    assert split_validation(df, 0.05, 42).split.tolist() == ["train"]


def test_webm_in_wav_file(tmp_path):
    path = tmp_path / "voice.wav"
    with av.open(str(path), mode="w", format="webm") as out:
        stream = out.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 960), dtype=np.int16), format="s16", layout="mono")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    assert duration_sec(path) == pytest.approx(0.02)
    assert load_audio(path).shape == (320,)


def test_no_mixing_frozen_and_legacy_sources():
    source = {"kind": "manifest", "splits": {"train": "train.jsonl"}}
    with pytest.raises(ValueError, match="frozen_dir"):
        build_asr_dataset_node({"frozen_dir": "v1", "sources": {"other": source}}, {})
