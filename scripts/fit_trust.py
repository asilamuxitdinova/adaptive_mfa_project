"""
Stage 5: fit the learned trust function from the Stage 2-4 measurements.

Reads (all written by earlier stages):
    results/degradation_face.json     face EER vs light and motion blur          (Stage 3)
    results/degradation_voice.json    voice EER per noise environment and level  (Stage 3)
    results/context_results.json      AudioSet babble / water-wind score per environment (Stage 4)
    results/keystroke_enrolment.json  keystroke EER vs number of enrolled sentences (Stage 2)

Voice EER model (the only fitted part; face and keystroke are interpolated measurements):
    EER = clean + (0.5 - clean) * sigmoid(a + b*level + c*babble + d*babble*level)
fitted on the 102 Stage 3 points (17 environments x 6 levels). Three versions are compared by
**leave-one-environment-out**: predict a whole environment's curve from its level and AudioSet
scores without having seen it:
    level only | level + babble (main, chosen in advance) | level + babble + water/wind

Run from the project root (CPU, seconds):
    python scripts/fit_trust.py

Outputs:
    results/trust_model.json   everything src/trust.py needs (Stage 6 and the website use it)
    results/trust_table.md     learned vs paper trust in typical situations, voice model comparison
    results/trust_curves.png   trust vs light / noise / enrolment, learned vs the paper's hard rules
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import adaptive_mfa_demo as paper  # noqa: E402
from src.trust import TrustModel, voice_eer_model, voice_features  # noqa: E402

# EER the paper used to scale each factor's Table II values (Table I, from the literature)
PAPER_EER = {"Face": 0.068, "Voice": 0.06, "Keystroke": 0.018, "Fingerprint": 0.02}
PAPER_ROW = {"Face": "Face (lip)", "Voice": "Voice", "Keystroke": "Keystroke",   # paper's closest factor
             "Fingerprint": "Fingerprint"}                                      # no data: paper's EER kept
VOICE_VARIANTS = {"level": "Noise level only (like the paper's dB rule)",
                  "level_babble": "Noise level + AudioSet babble score (main)",
                  "level_babble_water": "Noise level + babble + water/wind scores"}
MAIN_VOICE = "level_babble"

SITUATIONS = [   # phone on Wi-Fi; babble / water-wind as AST would report (typical Stage 4 values)
    dict(note="Office desk", lux=300, moving=False, noise_db=40, babble=0.03),
    dict(note="Dim living room", lux=30, moving=False, noise_db=40, babble=0.05),
    dict(note="Bedroom at night (lamp off)", lux=5, moving=False, noise_db=30, babble=0.03),
    dict(note="Walking along a street", lux=1000, moving=True, noise_db=65, babble=0.09),
    dict(note="Passenger in a car", lux=200, moving=False, noise_db=70, babble=0.03),
    dict(note="Busy cafeteria", lux=300, moving=False, noise_db=62, babble=0.57),
    dict(note="Loud restaurant", lux=150, moving=False, noise_db=70, babble=0.54),
    dict(note="Quiet park", lux=1000, moving=False, noise_db=55, babble=0.27),
]


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def load(path: Path):
    if not path.exists():
        raise SystemExit(f"missing {show(path)}: run the earlier stage that writes it first")
    return json.loads(path.read_text())


def fit_voice(points, clean, variant):
    """Least squares on log(EER), so small EERs (most points) count as much as large ones."""
    from scipy.optimize import least_squares
    db, b, w, eer = (np.array([p[k] for p in points]) for k in ("noise_db", "babble", "water_wind", "eer"))
    n = voice_features(db, b, w, variant).shape[-1]

    def residual(params):
        pred = voice_eer_model(params, clean, db, b, w, variant)
        return np.log(pred) - np.log(np.maximum(eer, 1e-4))

    x0 = np.zeros(n)
    x0[0], x0[1] = -4.0, 1.0
    return least_squares(residual, x0).x


def evaluate_voice(points, clean):
    envs = sorted({p["environment"] for p in points})
    out = {}
    for variant in VOICE_VARIANTS:
        errors, loud = [], []
        per_env = {}
        for e in envs:
            train = [p for p in points if p["environment"] != e]
            test = [p for p in points if p["environment"] == e]
            params = fit_voice(train, clean, variant)
            pred = np.array([voice_eer_model(params, clean, p["noise_db"], p["babble"], p["water_wind"], variant)
                             for p in test])
            true = np.array([p["eer"] for p in test])
            errors += list(np.abs(pred - true))
            loud += [abs(pp - t) for pp, t, p in zip(pred, true, test) if p["noise_db"] >= SPEECH_LOUD]
            per_env[e] = float(np.mean(np.abs(pred - true)))
        out[variant] = {"mae": float(np.mean(errors)), "mae_loud": float(np.mean(loud)),
                        "worst_environment": max(per_env, key=per_env.get), "per_environment_mae": per_env,
                        "params_all_data": fit_voice(points, clean, variant).tolist()}
    return out


SPEECH_LOUD = 65.0      # "loud" = noise at or above the speech level


def plot(path, tm, paper_rules):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    base = dict(device="HD", medium="WL", lux=300, moving=False, noise_db=40, babble=0.03, enrolled=5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    lux = np.logspace(0, 3.3, 120)
    for moving, style in ((False, "-"), (True, "--")):
        axes[0].plot(lux, [tm.trust("Face", {**base, "lux": x, "moving": moving}) for x in lux], style,
                     label=f"learned, {'walking' if moving else 'still'}")
    axes[0].plot(lux, [tm.paper_trust("Face", {**base, "lux": x}) for x in lux], color="k", linewidth=1,
                 label="paper (100-1000 lux rule, still)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("light (lux)")
    axes[0].set_title("Face")
    db = np.linspace(30, 75, 120)
    for b, name in ((0.03, "steady noise (car, office)"), (0.3, "some voices (park, metro)"), (0.57, "babble (cafeteria)")):
        axes[1].plot(db, [tm.trust("Voice", {**base, "noise_db": x, "babble": b}) for x in db], label=f"learned, {name}")
    axes[1].plot(db, [tm.paper_trust("Voice", {**base, "noise_db": x}) for x in db], color="k", linewidth=1,
                 label=f"paper (<= {paper_rules['max_noise_db']} dB rule)")
    axes[1].set_xlabel("background noise (dB)")
    axes[1].set_title("Voice")
    g = np.linspace(1, 10, 60)
    axes[2].plot(g, [tm.trust("Keystroke", {**base, "enrolled": x}) for x in g], label="learned")
    axes[2].axhline(tm.paper_trust("Keystroke", base), color="k", linewidth=1, label="paper (fixed)")
    axes[2].set_xlabel("enrolled sentences")
    axes[2].set_title("Keystroke")
    for ax in axes:
        ax.set_ylabel("trust (phone on Wi-Fi)")
        top = max([ax.get_ylim()[1]] + [max(line.get_ydata()) for line in ax.get_lines()])
        ax.set_ylim(0, 1.1 * top)                       # keep horizontal reference lines inside the frame
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--walking-blur", type=float, default=15.0,
                        help="motion blur (pixels on a 250-pixel photo) assumed for a walking user")
    args = parser.parse_args()
    r = args.results

    face_d = load(r / "degradation_face.json")["conditions"]
    clean_face = next(c["eer"] for c in face_d if c["condition"] == "clean")
    light = sorted((c for c in face_d if c["condition"] == "light"), key=lambda c: c["level"])
    blur = sorted((c for c in face_d if c["condition"] == "blur"), key=lambda c: c["level"])
    face = {"clean_eer": clean_face, "lux": [c["level"] for c in light], "light_eer": [c["eer"] for c in light],
            "blur_px": [0] + [c["level"] for c in blur], "blur_eer": [clean_face] + [c["eer"] for c in blur],
            "face_found_lux": [c["face_found"] for c in light], "walking_blur_px": args.walking_blur}

    voice_rows = load(r / "degradation_voice.json")["results"]
    clean_voice = next(v["eer"] for v in voice_rows if v["environment"] == "clean")
    scores = load(r / "context_results.json")["noise"]["per_environment"]
    if not all("babble" in v for v in scores.values()):
        raise SystemExit("context_results.json has no AudioSet scores: run scripts/train_context.py (run 2) first")
    points = [{"environment": v["environment"], "noise_db": v["ambient_db"], "eer": v["eer"],
               "babble": scores[v["environment"]]["babble"], "water_wind": scores[v["environment"]]["water_wind"]}
              for v in voice_rows if v["environment"] != "clean"]
    comparison = evaluate_voice(points, clean_voice)
    voice = {"clean_eer": clean_voice, "variant": MAIN_VOICE, "params": comparison[MAIN_VOICE]["params_all_data"],
             "speech_db": 65.0, "environment_scores": {e: {"babble": v["babble"], "water_wind": v["water_wind"],
                                                           "description": v["description"]} for e, v in scores.items()}}
    for v, c in comparison.items():
        print(f"  voice model {v:<19} unseen-environment error: {100 * c['mae']:.2f} points "
              f"(loud >= 65 dB: {100 * c['mae_loud']:.2f}); worst: {c['worst_environment']}")

    enrol = load(r / "keystroke_enrolment.json")["results"]["TypeNet-style LSTM (trained)"]
    keystroke = {"enrolled": sorted(int(g) for g in enrol), "eer": [enrol[str(g)]["eer"] for g in sorted(int(g) for g in enrol)]}

    prefs = {f: [v / (1 - PAPER_EER[f]) for v in paper.TRUST[row]] for f, row in PAPER_ROW.items()}
    model = {"date": str(date.today()), "face": face, "voice": voice, "keystroke": keystroke, "preferences": prefs,
             "paper_eer": PAPER_EER, "paper_table_ii": {f: list(paper.TRUST[row]) for f, row in PAPER_ROW.items()},
             "paper_rules": {"lux_range": list(paper.LUX_RANGE), "max_noise_db": paper.MAX_NOISE_DB,
                             "needs_light": ["Face"], "needs_quiet": ["Voice"], "needs_still": ["Face", "Voice"]},
             "scaling": "youden", "required_trust": paper.REQUIRED_TRUST, "u_max": paper.U_MAX,
             "voice_model_comparison": comparison}
    r.mkdir(parents=True, exist_ok=True)
    (r / "trust_model.json").write_text(json.dumps(model, indent=2))
    tm = TrustModel(model)

    lines = ["# Learned trust function (Stage 5)", "",
             f"Generated {model['date']} by `scripts/fit_trust.py`. Learned trust = the paper's device/network preference x "
             "(1 - 2 x EER measured in this situation), i.e. Youden's index, which is 0 for a coin-flip verifier. "
             "Phone on Wi-Fi; keystroke with 5 enrolled sentences. "
             "Paper = Table II value, or 0 where its hard rules (100-1000 lux, <= 60 dB, user still) exclude the factor.", "",
             "| Situation | Face: paper | Face: learned (EER) | Voice: paper | Voice: learned (EER) | Keystroke: paper | "
             "Keystroke: learned (EER) |", "|---|---|---|---|---|---|---|"]
    for s in SITUATIONS:
        ctx = {**s, "device": "HD", "medium": "WL", "enrolled": 5}
        cells = []
        for f in ("Face", "Voice", "Keystroke"):
            cells += [f"{tm.paper_trust(f, ctx):.2f}", f"{tm.trust(f, ctx):.2f} ({tm.eer(f, ctx):.1%})"]
        moving = ", walking" if s["moving"] else ""
        lines.append(f"| {s['note']} ({s['lux']} lux, {s['noise_db']} dB, babble {s['babble']:.2f}{moving}) | "
                     + " | ".join(cells) + " |")
    lines += ["", "## Why 1 - 2 x EER instead of the paper's 1 - EER", "",
              "Same factor (face, phone on Wi-Fi), different measured EERs:", "",
              "| Situation | EER | Paper scaling (1 - EER) | Youden scaling (1 - 2 EER) |", "|---|---|---|---|"]
    for note, lux in (("Office", 300), ("Dim room", 10), ("Night", 3), ("Almost dark", 1)):
        ctx = {"device": "HD", "medium": "WL", "lux": lux, "moving": False}
        lines.append(f"| {note} ({lux} lux) | {tm.eer('Face', ctx):.1%} | {tm.trust('Face', ctx, 'paper'):.2f} | "
                     f"{tm.trust('Face', ctx, 'youden'):.2f} |")
    lines += ["", "With the paper's scaling, a face check that is no better than a coin flip (1 lux) would still keep "
              "about half its trust; Youden's index gives it none.", "",
              "## Voice EER model: predicting environments it has never seen", "",
              "Mean absolute error of the predicted EER (percentage points) when an environment is left out of the fit. "
              f"Without noise, voice EER is {clean_voice:.2%}.", "",
              "| Model | Error, all levels | Error, noise >= 65 dB | Worst environment |", "|---|---|---|---|"]
    for v, c in comparison.items():
        lines.append(f"| {VOICE_VARIANTS[v]} | {100 * c['mae']:.2f} | {100 * c['mae_loud']:.2f} | "
                     f"{scores[c['worst_environment']]['description']} |")
    lines += ["", f"Face: walking is taken as {args.walking_blur:g} px of motion blur (Stage 3). Keystroke EER by enrolled "
              "sentences: " + ", ".join(f"{g}: {e:.2%}" for g, e in zip(keystroke["enrolled"], keystroke["eer"])) + "."]
    (r / "trust_table.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(r / 'trust_model.json')} and {show(r / 'trust_table.md')}")
    plot(r / "trust_curves.png", tm, model["paper_rules"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
