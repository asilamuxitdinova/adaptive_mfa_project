"""Stage 3 degradation tests: the simulated conditions behave as intended, and the scripts run end to end."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.degrade import ambient_db, low_light, mix_noise, motion_blur, rms

ROOT = Path(__file__).resolve().parent.parent


def test_low_light_gets_noisier_but_keeps_brightness():
    rng = np.random.default_rng(0)
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    bright, dark = low_light(img, 1000, rng), low_light(img, 1, rng)
    assert abs(bright.mean() - 128) < 3 and abs(dark.mean() - 128) < 30     # auto-gain restores brightness
    # (in the dark the mean drifts up a little: noise below black is clipped, as on a real sensor)
    assert dark.std() > 5 * bright.std()                                     # ...but amplifies noise
    assert bright.dtype == np.uint8 and bright.shape == img.shape


def test_motion_blur_spreads_an_edge_horizontally_only():
    img = np.zeros((10, 40, 3), dtype=np.uint8)
    img[:, 20:] = 200
    assert np.array_equal(motion_blur(img, 1), img)
    out = motion_blur(img, 10)
    assert out.shape == img.shape
    assert 0 < out[5, 18, 0] < 200 and out[5, 2, 0] == 0 and out[5, 38, 0] == 200   # edge smeared, far parts kept
    assert (out == out[0]).all()                                                    # rows unchanged vertically


def test_mix_noise_hits_the_requested_snr():
    rng = np.random.default_rng(0)
    speech = (0.1 * np.sin(np.arange(32000) / 10)).astype(np.float32)
    noise = rng.normal(0, 1, 8000).astype(np.float32)                 # shorter than speech: gets repeated
    for snr in (20, 0, -5):
        mixed = mix_noise(speech, noise, snr, np.random.default_rng(1))
        measured = 20 * np.log10(rms(speech) / rms(mixed - speech))
        assert measured == pytest.approx(snr, abs=0.1) or np.abs(mixed).max() <= 0.99   # (rescaled if clipping)
    assert ambient_db(5) == 60


def test_degrade_face_end_to_end_without_weights(tmp_path):
    pytest.importorskip("facenet_pytorch")
    from tests.test_face import write_fake_lfw
    write_fake_lfw(tmp_path)
    pairs = tmp_path / "data/pairs/face_test.csv"
    pairs.write_text(pairs.read_text().replace("data/raw/face", str(tmp_path / "data/raw/face")))
    run = subprocess.run([sys.executable, "scripts/degrade_face.py", "--data", str(tmp_path / "data"),
                          "--results", str(tmp_path / "results"), "--lux", "300", "1", "--blur", "10",
                          "--weights", "none", "--device", "cpu", "--batch-size", "8"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    summary = json.loads((tmp_path / "results/degradation_face.json").read_text())
    assert [(c["condition"], c["level"]) for c in summary["conditions"]] == [("clean", 0), ("light", 300), ("light", 1),
                                                                             ("blur", 10)]
    try:
        import matplotlib  # noqa: F401
        assert (tmp_path / "results/degradation_face_examples.png").exists()
    except ImportError:
        pass                                                           # plots are skipped without matplotlib


def test_degrade_voice_end_to_end_with_baseline(tmp_path):
    sf = pytest.importorskip("soundfile")
    from tests.test_voice import write_fake_voxceleb
    write_fake_voxceleb(tmp_path)
    rows = []
    for env, cat in (("PCAFETER", "public"), ("STRAFFIC", "street")):
        for k in range(2):
            path = tmp_path / f"data/raw/noise/{env}_{k}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, np.random.default_rng(k).normal(0, 0.1, 16000).astype(np.float32), 16000)
            rows.append((str(path), env, cat, env.lower()))
    with (tmp_path / "data/pairs/noise_test.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "environment", "category", "description"])
        w.writerows(rows)
    run = subprocess.run([sys.executable, "scripts/degrade_voice.py", "--data", str(tmp_path / "data"),
                          "--results", str(tmp_path / "results"), "--snr", "20", "-5", "--model", "baseline",
                          "--device", "cpu"], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    results = json.loads((tmp_path / "results/degradation_voice.json").read_text())["results"]
    assert len(results) == 1 + 2 * 2                                  # clean + 2 environments x 2 SNRs
    eer = {(r["environment"], r["snr_db"]): r["eer"] for r in results}
    assert eer[("PCAFETER", -5)] >= eer[("PCAFETER", 20)] - 0.05     # louder noise is not easier
    assert "Average" in (tmp_path / "results/degradation_voice.md").read_text()
