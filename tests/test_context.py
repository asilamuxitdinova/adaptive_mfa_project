"""Stage 4 context-sensing tests on synthetic sensor data (no downloads)."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.context import (MOTION_FEATURE_NAMES, NOISE_FEATURE_NAMES, WINDOW, accel_magnitude_std, motion_features,
                         noise_features, windows)

pytest.importorskip("sklearn")
ROOT = Path(__file__).resolve().parent.parent


def walking(n, rng, steps_hz=2.0):
    t = np.arange(n) / 50
    acc = np.stack([np.sin(2 * np.pi * steps_hz * t), 9.8 + 3 * np.sin(2 * np.pi * steps_hz * t + 1),
                    np.cos(2 * np.pi * steps_hz * t)], 1) + rng.normal(0, 0.3, (n, 3))
    return acc.astype(np.float32), (0.5 * acc[:, ::-1] - [0, 4.9, 0]).astype(np.float32)


def still(n, rng):
    acc = np.array([0.1, 9.8, 0.2]) + rng.normal(0, 0.05, (n, 3))
    return acc.astype(np.float32), rng.normal(0, 0.02, (n, 3)).astype(np.float32)


def test_motion_features_find_the_step_rhythm():
    rng = np.random.default_rng(0)
    a, g = walking(WINDOW, rng)
    f = motion_features(a, g)
    assert f.shape == (len(MOTION_FEATURE_NAMES),)
    assert abs(f[MOTION_FEATURE_NAMES.index("acc_mag_freq")] - 2.0) < 0.5      # ~2 steps per second
    assert accel_magnitude_std(a) > 10 * accel_magnitude_std(still(WINDOW, rng)[0])
    assert windows(0, 300) == [0, 64, 128]


def babble(seconds, rng, rate=16_000):
    """Noise whose loudness pulses at 4 Hz, like the syllables of speech."""
    t = np.arange(int(seconds * rate)) / rate
    return (rng.normal(0, 1, len(t)) * (1.2 + np.sin(2 * np.pi * 4 * t))).astype(np.float32) * 0.05


def test_noise_features_ignore_loudness_and_detect_speech_rhythm():
    rng = np.random.default_rng(0)
    steady = rng.normal(0, 0.05, 64000).astype(np.float32)
    f_quiet, f_loud = noise_features(steady), noise_features(steady * 10)
    assert f_quiet.shape == (len(NOISE_FEATURE_NAMES),)
    assert np.allclose(f_quiet, f_loud, atol=1e-3)                          # level is measured separately
    rhythm = NOISE_FEATURE_NAMES.index("speech_rhythm")
    assert noise_features(babble(4, rng))[rhythm] > 2 * f_quiet[rhythm]


def write_fake_context_data(root: Path):
    import soundfile as sf
    rng = np.random.default_rng(0)
    raw = root / "data/raw/motion/extracted"
    raw.mkdir(parents=True)
    segs = []
    for user in range(1, 5):
        acc, gyro, pos = [], [], 0
        for activity, moving in (("walking", 1), ("sitting", 0), ("walking_upstairs", 1), ("standing", 0)):
            a, g = (walking if moving else still)(400, rng, *(() if not moving else (1.6 + 0.2 * user,)))
            acc.append(a)
            gyro.append(g)
            segs.append((user, user, activity, moving, pos, pos + 400))
            pos += 400
        np.savetxt(raw / f"acc_exp{user:02d}_user{user:02d}.txt", np.concatenate(acc))
        np.savetxt(raw / f"gyro_exp{user:02d}_user{user:02d}.txt", np.concatenate(gyro))
    pairs = root / "data/pairs"
    pairs.mkdir(parents=True)
    with (pairs / "motion_segments.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "user", "activity", "moving", "start_sample", "end_sample", "acc_path", "gyro_path"])
        for e, u, act, mov, s, t in segs:
            w.writerow([e, u, act, mov, s, t, raw / f"acc_exp{e:02d}_user{u:02d}.txt", raw / f"gyro_exp{e:02d}_user{u:02d}.txt"])
    envs = {"PCAFETER": True, "PRESTO": True, "TCAR": False, "OOFFICE": False}
    for split, n in (("train", 4), ("test", 2)):
        rows = []
        for env, harm in envs.items():
            for k in range(n):
                path = root / f"data/raw/noise/{split}/{env}_{k}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, babble(2, rng) if harm else rng.normal(0, 0.05, 32000).astype(np.float32), 16000)
                rows.append((path, env, "x", env.lower()))
        with (pairs / f"noise_{split}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "environment", "category", "description"])
            w.writerows(rows)
    deg = {"results": [{"environment": e, "snr_db": 0.0, "eer": 0.05 if h else 0.014} for e, h in envs.items()]}
    (root / "degradation_voice.json").write_text(json.dumps(deg))


def test_train_context_end_to_end(tmp_path):
    pytest.importorskip("soundfile")
    write_fake_context_data(tmp_path)
    run = subprocess.run([sys.executable, "scripts/train_context.py", "--data", str(tmp_path / "data"),
                          "--results", str(tmp_path / "results"), "--models", str(tmp_path / "models"),
                          "--degradation", str(tmp_path / "degradation_voice.json"), "--audio-tagger", "none",
                          "--device", "cpu"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    summary = json.loads((tmp_path / "results/context_results.json").read_text())
    assert summary["motion"]["users"] == 4
    assert summary["motion"]["random_forest"]["accuracy"] > 0.9               # walking vs sitting is easy here
    assert summary["noise"]["harmful_environments"] == ["PCAFETER", "PRESTO"]
    handmade = summary["noise"]["variants"]["handmade"]
    assert handmade["leave_one_environment_out"]["accuracy"] > 0.9           # rhythm generalizes to unseen envs here
    assert summary["noise"]["main_variant"] == "handmade"                    # no tagger -> falls back
    assert (tmp_path / "models/context_motion.joblib").exists() and (tmp_path / "models/context_noise.joblib").exists()
    assert "Unseen environment" in (tmp_path / "results/context_results.md").read_text()


def test_audioset_group_scores_combine_class_probabilities():
    from src.audio_tags import group_scores
    labels = ["Speech", "Music", "Water", "Wind", "Crowd"]
    probs = np.array([[0.5, 0.9, 0.0, 0.0, 0.5],      # speech + crowd -> babble likely
                      [0.0, 0.9, 0.2, 0.5, 0.0]])     # water + wind
    g = group_scores(probs, labels)
    assert g["babble"] == pytest.approx([0.75, 0.0])      # 1 - (1-0.5)(1-0.5)
    assert g["water_wind"] == pytest.approx([0.0, 0.6])   # 1 - (1-0.2)(1-0.5)
