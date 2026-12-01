"""Stage 5 learned-trust tests on small hand-made measurement files."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.trust import TrustModel, voice_eer_model

ROOT = Path(__file__).resolve().parent.parent

MODEL = {
    "face": {"clean_eer": 0.01, "lux": [1, 10, 100, 1000], "light_eer": [0.5, 0.05, 0.01, 0.01],
             "blur_px": [0, 15], "blur_eer": [0.01, 0.05], "walking_blur_px": 15},
    "voice": {"clean_eer": 0.014, "variant": "level_babble", "params": [-3.0, 1.0, 0.0, 2.0]},
    "keystroke": {"enrolled": [1, 5, 10], "eer": [0.05, 0.03, 0.025]},
    "preferences": {f: [2.0, 1.8, 1.0, 2.0, 1.9, 0.9] for f in ("Face", "Voice", "Keystroke")},
    "paper_eer": {"Face": 0.068, "Voice": 0.06, "Keystroke": 0.018},
    "paper_table_ii": {f: [1.9, 1.7, 0.95, 1.9, 1.8, 0.85] for f in ("Face", "Voice", "Keystroke")},
    "paper_rules": {"lux_range": [100, 1000], "max_noise_db": 60, "needs_light": ["Face"],
                    "needs_quiet": ["Voice"], "needs_still": ["Face", "Voice"]},
    "scaling": "youden",
}


def test_face_eer_interpolates_light_and_adds_motion():
    tm = TrustModel(MODEL)
    assert tm.face_eer(1000) == pytest.approx(0.01)
    assert tm.face_eer(5000) == pytest.approx(0.01)                     # flat beyond the measured range
    assert 0.01 < tm.face_eer(30) < 0.05                                # between 10 and 100 lux (log scale)
    assert tm.face_eer(300, moving=True) == pytest.approx(0.05)         # walking = 15 px blur
    assert tm.face_eer(10, moving=True) == pytest.approx(0.09)          # excess errors add: 0.01 + 0.04 + 0.04


def test_voice_model_rises_with_noise_and_babble():
    clean = 0.014
    quiet = voice_eer_model([-3, 1, 0, 2], clean, 30, 0.5)
    loud_steady = voice_eer_model([-3, 1, 0, 2], clean, 70, 0.0)
    loud_babble = voice_eer_model([-3, 1, 0, 2], clean, 70, 0.6)
    assert clean < quiet < loud_steady < loud_babble < 0.5


def test_youden_scaling_gives_no_trust_to_a_coin_flip():
    tm = TrustModel(MODEL)
    assert tm.accuracy_weight(0.5) == 0.0 and tm.accuracy_weight(0.5, "paper") == 0.5
    office = dict(device="HD", medium="WL", lux=300, moving=False, noise_db=40, babble=0.03, enrolled=5)
    dark = {**office, "lux": 1}
    assert tm.trust("Face", dark) == pytest.approx(0.0)
    assert tm.trust("Face", office) == pytest.approx(1.45 * 0.98)       # preference (HD 1.0 + WL 1.9) / 2 x (1 - 2 x 0.01)
    assert tm.trust("Keystroke", {**office, "enrolled": 1}) < tm.trust("Keystroke", {**office, "enrolled": 10})


def test_paper_trust_applies_hard_rules():
    tm = TrustModel(MODEL)
    ctx = dict(device="HD", medium="WL", lux=50, moving=False, noise_db=70)
    assert tm.paper_trust("Face", ctx) == 0.0 and tm.paper_trust("Voice", ctx) == 0.0
    assert tm.paper_trust("Keystroke", ctx) == pytest.approx((0.95 + 1.8) / 2)     # HD and WL columns


def test_fit_trust_end_to_end(tmp_path):
    pytest.importorskip("scipy")
    r = tmp_path / "results"
    r.mkdir()
    face = [{"condition": "clean", "level": 0, "eer": 0.007, "face_found": 1.0}] + \
           [{"condition": "light", "level": lux, "eer": e, "face_found": 1.0}
            for lux, e in ((1000, 0.007), (100, 0.007), (10, 0.02), (3, 0.14), (1, 0.48))] + \
           [{"condition": "blur", "level": b, "eer": e, "face_found": 1.0} for b, e in ((6, 0.01), (15, 0.047), (25, 0.12))]
    (r / "degradation_face.json").write_text(json.dumps({"conditions": face}))
    envs = {f"E{i}": (0.6 if i % 3 == 0 else 0.03) for i in range(9)}              # every third env is babble
    rows = [{"environment": "clean", "snr_db": None, "ambient_db": None, "eer": 0.014}]
    for e, b in envs.items():
        for db in (35, 45, 55, 60, 65, 70):
            eer = voice_eer_model([-3.5, 1.2, 0.0, 2.5], 0.014, db, b)                 # babble makes loud noise worse
            rows.append({"environment": e, "snr_db": 65 - db, "ambient_db": db, "eer": float(eer)})
    (r / "degradation_voice.json").write_text(json.dumps({"results": rows}))
    (r / "context_results.json").write_text(json.dumps({"noise": {"per_environment": {
        e: {"babble": b, "water_wind": 0.01, "description": e.lower()} for e, b in envs.items()}}}))
    (r / "keystroke_enrolment.json").write_text(json.dumps({"results": {"TypeNet-style LSTM (trained)": {
        g: {"eer": e} for g, e in (("1", 0.05), ("2", 0.037), ("5", 0.028), ("7", 0.027), ("10", 0.025))}}}))
    run = subprocess.run([sys.executable, "scripts/fit_trust.py", "--results", str(r)], cwd=ROOT,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    model = json.loads((r / "trust_model.json").read_text())
    comp = model["voice_model_comparison"]
    assert comp["level_babble"]["mae_loud"] < comp["level"]["mae_loud"]        # babble explains the data here
    tm = TrustModel(model)
    restaurant = dict(device="HD", medium="WL", noise_db=70, babble=0.6)
    car = {**restaurant, "babble": 0.03}
    assert tm.voice_eer(70, 0.6) > tm.voice_eer(70, 0.03)
    assert tm.trust("Voice", car) > tm.trust("Voice", restaurant)
    assert "Youden" in (r / "trust_table.md").read_text()
