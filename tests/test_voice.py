"""
Voice verifier tests on synthetic speakers: each fake speaker hums at their own pitch with their
own overtones. No VoxCeleb download and no pretrained models needed.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")
from src.metrics import far_at_frr, frr_at_far  # noqa: E402
from src.verifiers.voice import WeSpeakerEmbedder, baseline_embedding, fbank, load_audio  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def fake_voice(pitch, overtones, seconds, rng, sr=16_000):
    t = np.arange(int(seconds * sr)) / sr
    wav = sum(a * np.sin(2 * np.pi * pitch * (k + 1) * t) for k, a in enumerate(overtones))
    return (0.3 * wav / np.abs(wav).max() + rng.normal(0, 0.01, len(t))).astype(np.float32)


def write_fake_voxceleb(root: Path, speakers=6, clips=4, seed=0):
    rng = np.random.default_rng(seed)
    files = {}
    for s in range(speakers):
        pitch, overtones = 90 + 25 * s, rng.uniform(0.1, 1.0, 6)
        for c in range(clips):
            path = root / "data/raw/voice/test" / f"id{s:05d}-clip-{c:05d}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, fake_voice(pitch * rng.uniform(0.98, 1.02), overtones, rng.uniform(1.0, 2.0), rng), 16_000)
            files.setdefault(f"id{s:05d}", []).append(str(path))
    rows = []
    for spk, paths in files.items():
        others = [p for o, ps in files.items() if o != spk for p in ps]
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                rows.append((1, paths[i], paths[j], spk, spk))
                imp = others[(i * 7 + j) % len(others)]
                rows.append((0, paths[i], imp, spk, Path(imp).name.split("-")[0]))
    out = root / "data/pairs/voice_test.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "path_a", "path_b", "speaker_a", "speaker_b"])
        w.writerows(rows)


def test_load_audio_resamples_and_mixes_to_mono(tmp_path):
    stereo = np.stack([np.zeros(8000), np.ones(8000) * 0.5], axis=1).astype(np.float32)
    sf.write(tmp_path / "a.wav", stereo, 8000)
    wav = load_audio(tmp_path / "a.wav")
    assert wav.ndim == 1 and abs(len(wav) - 16000) <= 2      # 1 s at 16 kHz
    assert np.allclose(wav[100:-100], 0.25, atol=0.02)


def test_fbank_shape_and_mean_removed():
    feats = fbank(fake_voice(120, [1, 0.5], 1.0, np.random.default_rng(0))).numpy()
    assert feats.shape[1] == 80 and 95 <= feats.shape[0] <= 100      # 10 ms frames
    assert np.allclose(feats.mean(axis=0), 0, atol=1e-3)


def test_wespeaker_embedder_feeds_fbank_and_normalizes():
    class FakeInput:
        name = "feats"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _, inputs):
            x = inputs["feats"]
            assert x.dtype == np.float32 and x.shape[0] == 1 and x.shape[2] == 80
            return [np.full((1, 256), 3.0, dtype=np.float32)]

    emb = WeSpeakerEmbedder(session=FakeSession())(fake_voice(150, [1], 0.5, np.random.default_rng(0)))
    assert emb.shape == (256,) and np.isclose(np.linalg.norm(emb), 1.0)


def test_operating_point_helpers():
    labels = np.array([1] * 10 + [0] * 100)
    scores = np.r_[np.linspace(0.5, 1.0, 10), np.linspace(0.0, 0.9, 100)]
    assert frr_at_far(scores, labels, 0.01) == pytest.approx(0.8)
    assert far_at_frr(scores, labels, 0.0) == pytest.approx(0.45, abs=0.01)   # accept all genuine (>= 0.5)


def test_evaluate_voice_end_to_end_with_baseline(tmp_path):
    write_fake_voxceleb(tmp_path)
    results = tmp_path / "results"
    run = subprocess.run([sys.executable, "scripts/evaluate_voice.py", "--data", str(tmp_path / "data"),
                          "--results", str(results), "--models", "baseline", "--device", "cpu"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    summary = json.loads((results / "voice_results.json").read_text())
    assert summary["clips"] == 24 and len(summary["test_speakers"]) == 6
    assert summary["baseline"]["eer"] <= 0.2                 # distinct pitches are easy for spectrum statistics
    assert "crossover 6%" in (results / "voice_results.md").read_text()
    assert baseline_embedding(fake_voice(100, [1], 1.0, np.random.default_rng(1))).shape == (80,)
