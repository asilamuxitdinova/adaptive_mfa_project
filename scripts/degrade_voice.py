"""
Stage 3: how voice verification degrades in background noise.

Uses the voice test pairs and the pretrained WeSpeaker model from Stage 2. The enrolment clip
(first of each pair) stays clean; the login clip (second) gets real background noise from the
DEMAND recordings (test part, never used elsewhere) at several signal-to-noise ratios (SNR).
Each login clip keeps the same noise recording at every SNR, so only the loudness changes.

SNR is converted to an approximate ambient noise level (dB SPL) assuming speech reaches the phone
at 65 dB (see src/degrade.py), so results can be compared with the paper's limit of 60 dB.

Run from the project root (~25 s per condition; 17 environments x 6 levels ~ 45 min):
    python scripts/degrade_voice.py
    python scripts/degrade_voice.py --environments PCAFETER STRAFFIC TMETRO --snr 20 5 -5   # quick subset

Outputs:
    results/degradation_voice.json / .md   EER per environment and SNR
    results/degradation_voice.png          EER vs noise level, per environment category
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.degrade import SPEECH_DB_SPL, ambient_db, mix_noise  # noqa: E402
from src.metrics import compute_eer, frr_at_far  # noqa: E402
from src.verifiers.voice import WeSpeakerEmbedder, baseline_embedding, load_audio  # noqa: E402

PAPER = {"far": 0.02, "frr": 0.10, "max_noise_db": 60}   # Table I + usability (Table IV: voice needs <= 60 dB)


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot(path, results, snrs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    by_cat = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r["snr_db"] is not None:                      # skip the no-noise reference row
            by_cat[r["category"]][r["snr_db"]].append(r["eer"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = [ambient_db(s) for s in snrs]
    for cat in sorted(by_cat):
        ax.plot(xs, [100 * np.mean(by_cat[cat][s]) for s in snrs], marker="o", label=cat)
    overall = [100 * np.mean([r["eer"] for r in results if r["snr_db"] == s]) for s in snrs]   # clean row has None
    ax.plot(xs, overall, color="k", linewidth=2.5, label="all environments")
    clean = [r for r in results if r["environment"] == "clean"]
    if clean:
        ax.axhline(100 * clean[0]["eer"], color="grey", linestyle=":", label="no noise")
    ax.axvline(PAPER["max_noise_db"], color="r", linestyle="--", linewidth=1, label="paper's limit (60 dB)")
    ax.set_xlabel(f"ambient noise (dB SPL, speech at {SPEECH_DB_SPL:g} dB)")
    ax.set_ylabel("EER (%)")
    ax.set_title("Voice: background noise on the login clip")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    sec = ax.secondary_xaxis("top", functions=(lambda d: SPEECH_DB_SPL - d, lambda s: SPEECH_DB_SPL - s))
    sec.set_xlabel("SNR (dB)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--snr", type=float, nargs="+", default=[30, 20, 10, 5, 0, -5])
    parser.add_argument("--environments", nargs="*", help="DEMAND codes (default: all in noise_test.csv)")
    parser.add_argument("--model", choices=("wespeaker", "baseline"), default="wespeaker")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    resolve = lambda p: ROOT / p if not Path(p).is_absolute() else Path(p)   # noqa: E731

    pairs = read_csv(args.data / "pairs" / "voice_test.csv")
    labels = np.array([int(r["label"]) for r in pairs])
    clips = sorted({r[k] for r in pairs for k in ("path_a", "path_b")})
    login = sorted({r["path_b"] for r in pairs})
    row = {p: i for i, p in enumerate(clips)}
    login_row = {p: i for i, p in enumerate(login)}
    rows_a = np.array([row[r["path_a"]] for r in pairs])
    rows_b = np.array([login_row[r["path_b"]] for r in pairs])

    noise_rows = read_csv(args.data / "pairs" / "noise_test.csv")
    envs = defaultdict(list)
    info = {}
    for r in noise_rows:
        if not args.environments or r["environment"] in args.environments:
            envs[r["environment"]].append(r["path"])
            info[r["environment"]] = (r["category"], r["description"])
    if not envs:
        raise SystemExit("no matching noise environments in noise_test.csv")
    snrs = sorted(args.snr, reverse=True)
    print(f"{len(pairs):,} pairs | {len(login)} login clips | {len(envs)} environments x {len(snrs)} SNR levels")

    audio = {p: load_audio(resolve(p)) for p in clips}
    noise_audio = {p: load_audio(resolve(p)) for paths in envs.values() for p in paths}
    embed = WeSpeakerEmbedder(device) if args.model == "wespeaker" else baseline_embedding
    enrol = np.stack([embed(audio[p]) for p in clips])

    def evaluate(login_vectors):
        scores = (enrol[rows_a] * login_vectors[rows_b]).sum(axis=1)
        res = compute_eer(scores, labels)
        return res.eer, frr_at_far(scores, labels, PAPER["far"])

    clean_eer, clean_frr = evaluate(np.stack([enrol[row[p]] for p in login]))
    results = [{"environment": "clean", "category": "none", "description": "no noise", "snr_db": None,
                "ambient_db": None, "eer": clean_eer, "frr_at_paper_far": clean_frr}]
    print(f"  clean: EER {clean_eer:.2%}")
    for e, env in enumerate(sorted(envs)):
        # the noise recording and start point for each login clip depend only on (seed, environment, clip)
        choice = []
        for i, p in enumerate(login):
            rng = np.random.default_rng([args.seed, e, i])
            choice.append((envs[env][int(rng.integers(len(envs[env])))], int(rng.integers(1 << 31))))
        for snr in snrs:
            t0 = time.time()
            vectors = np.stack([embed(mix_noise(audio[p], noise_audio[n], snr, np.random.default_rng(s)))
                                for p, (n, s) in zip(login, choice)])
            eer, frr = evaluate(vectors)
            results.append({"environment": env, "category": info[env][0], "description": info[env][1],
                            "snr_db": snr, "ambient_db": ambient_db(snr), "eer": eer, "frr_at_paper_far": frr})
            print(f"  {env:<9} SNR {snr:>5g} dB (~{ambient_db(snr):g} dB SPL): EER {eer:6.2%} | "
                  f"FRR at FAR 2%: {frr:6.2%} | {time.time() - t0:.0f}s", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {"date": str(date.today()), "model": args.model, "pairs": len(pairs), "login_clips": len(login),
               "speech_db_spl": SPEECH_DB_SPL, "paper": PAPER, "results": results}
    (args.results / "degradation_voice.json").write_text(json.dumps(summary, indent=2))

    head = "| Environment | " + " | ".join(f"SNR {s:g} dB (~{ambient_db(s):g} dB)" for s in snrs) + " |"
    lines = ["# Voice verification in background noise (Stage 3)", "",
             f"{len(pairs):,} voice test pairs; the enrolment clip stays clean and the login clip gets real DEMAND "
             f"noise. Model: {args.model}. Noise level in dB SPL assumes speech at {SPEECH_DB_SPL:g} dB. "
             f"Without noise: EER {clean_eer:.2%}. Generated {summary['date']} by `scripts/degrade_voice.py`.", "",
             "**EER**", "", head, "|---|" + "---|" * len(snrs)]
    for env in sorted(envs):
        cells = [next(r["eer"] for r in results if r["environment"] == env and r["snr_db"] == s) for s in snrs]
        lines.append(f"| {info[env][1]} ({info[env][0]}) | " + " | ".join(f"{c:.2%}" for c in cells) + " |")
    avg = [np.mean([r["eer"] for r in results if r["snr_db"] == s]) for s in snrs]
    lines.append("| **Average** | " + " | ".join(f"**{a:.2%}**" for a in avg) + " |")
    lines += ["", f"Paper (usability notes): voice works up to {PAPER['max_noise_db']} dB of ambient noise; "
              f"FAR {PAPER['far']:.0%}, FRR {PAPER['frr']:.0%}."]
    (args.results / "degradation_voice.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'degradation_voice.md')} and degradation_voice.json")
    plot(args.results / "degradation_voice.png", results, snrs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
