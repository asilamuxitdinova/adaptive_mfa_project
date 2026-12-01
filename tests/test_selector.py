"""Stage 6 selector tests on a small hand-made trust model."""
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

from src.selector import Selector
from src.trust import TrustModel
from tests.test_trust import MODEL

ROOT = Path(__file__).resolve().parent.parent


def model():
    m = copy.deepcopy(MODEL)
    m["preferences"]["Fingerprint"] = [2.0, 1.8, 1.0, 2.0, 1.9, 0.9]
    m["paper_table_ii"]["Fingerprint"] = [1.9, 1.7, 0.95, 1.9, 1.8, 0.85]
    m["paper_eer"]["Fingerprint"] = 0.02
    m.update(required_trust=2.5, u_max=3.97)
    return m


OFFICE = dict(device="FD", medium="WI", lux=300, moving=False, noise_db=35, babble=0.03, enrolled=5)


def test_adaptive_reaches_required_trust_and_never_repeats():
    sel, rng = Selector(TrustModel(model())), random.Random(0)
    previous = ()
    for _ in range(6):
        picks, ok = sel.adaptive(OFFICE, previous, rng, "learned")
        assert ok and sel.set_trust(picks, OFFICE, "learned") >= 2.5
        assert set(picks) != set(previous)
        previous = picks


def test_paper_rules_and_learned_guard_drop_factors_in_the_dark():
    sel, rng = Selector(TrustModel(model())), random.Random(0)
    dark = {**OFFICE, "lux": 1}
    for _ in range(5):
        assert "Face" not in sel.adaptive(dark, (), rng, "paper")[0]            # paper: outside 100-1000 lux
        assert "Face" not in sel.adaptive(dark, (), rng, "learned", 0.05)[0]    # guard: predicted EER 50%
    dim = {**OFFICE, "lux": 50}                                                 # paper excludes, data says fine
    assert sel.factor_trust("Face", dim, "paper") == 0 and sel.factor_trust("Face", dim, "learned") > 1.5


def test_optimal_ignores_the_situation():
    sel = Selector(TrustModel(model()))
    assert sel.optimal(OFFICE) == sel.optimal({**OFFICE, "lux": 1, "noise_db": 75, "moving": True})


def test_evaluate_selector_end_to_end(tmp_path):
    m = model()
    m["voice"]["environment_scores"] = {"E1": {"babble": 0.03, "water_wind": 0.0, "description": "quiet"},
                                        "E2": {"babble": 0.6, "water_wind": 0.0, "description": "babble"}}
    (tmp_path / "trust_model.json").write_text(json.dumps(m))
    rows = [{"environment": "clean", "ambient_db": None, "eer": 0.014}] + [
        {"environment": e, "ambient_db": float(db), "eer": 0.014 if e == "E1" or db < 65 else 0.15}
        for e in ("E1", "E2") for db in (35, 45, 55, 60, 65, 70)]
    (tmp_path / "degradation_voice.json").write_text(json.dumps({"results": rows}))
    run = subprocess.run([sys.executable, "scripts/evaluate_selector.py", "--results", str(tmp_path), "--sessions", "50"],
                         cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    out = json.loads((tmp_path / "selector_results.json").read_text())
    s = out["summary"]
    assert out["triggers"] == 400 and len(out["scenarios"]) == 8
    assert s["learned_guarded"]["failing_factor_rate"] == 0.0                   # guard never uses a failing factor
    assert s["optimal"]["repeat_rate"] > s["learned_guarded"]["repeat_rate"]    # static repeats itself
    assert "Learned + guard picks" in (tmp_path / "selector_results.md").read_text()
