"""
Stage 2: measure EER / FAR / FRR of the voice (speaker) verifiers on the held-out test speakers.

Evaluates data/pairs/voice_test.csv (from prepare_data.py: mini VoxCeleb1, 10 test speakers,
300 clips, all same-speaker pairs plus as many different-speaker pairs) with:
  - the baseline (log-mel spectrum statistics, no learning)
  - WeSpeaker ResNet34, pretrained on VoxCeleb2 only: has never heard these speakers (main result)
  - SpeechBrain ECAPA-TDNN, pretrained on VoxCeleb1+2: these speakers were in its training data,
    so its result is optimistic (shown for comparison; skip with --models baseline wespeaker)
and compares the results with the voice values the paper took from the literature.

Run from the project root. The first run downloads the models (~27 MB + ~90 MB) into the
Hugging Face cache:
    python scripts/evaluate_voice.py

Outputs:
    results/voice_results.json    all numbers
    results/voice_results.md      readable summary table
    results/voice_scores.png      same-speaker vs different-speaker score distributions
"""
import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.metrics import compute_eer, far_at_frr, frr_at_far  # noqa: E402
from src.verifiers.voice import (EcapaEmbedder, WeSpeakerEmbedder, baseline_embedding, cosine_scores,  # noqa: E402
                                 load_audio)

# Voice values in the paper's Table I (from earlier literature: pitch and formant features)
PAPER = {"far": 0.02, "frr": 0.10, "crossover": 0.06}

MODELS = {"baseline": "Baseline (log-mel statistics, no learning)",
          "wespeaker": WeSpeakerEmbedder.name, "ecapa": EcapaEmbedder.name}


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_pairs(path: Path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return ([r["path_a"] for r in rows], [r["path_b"] for r in rows],
            np.array([int(r["label"]) for r in rows]), sorted({r[k] for r in rows for k in ("speaker_a", "speaker_b")}))


def make_embedder(name, device):
    if name == "baseline":
        return baseline_embedding
    return WeSpeakerEmbedder(device) if name == "wespeaker" else EcapaEmbedder(device)


def plot(path, curves, labels):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: skipping the score plot)")
        return
    fig, axes = plt.subplots(1, len(curves), figsize=(6 * len(curves), 4))
    for ax, (name, (scores, res)) in zip(np.atleast_1d(axes), curves.items()):
        bins = np.linspace(scores.min(), scores.max(), 61) if np.ptp(scores) > 1e-6 else 10
        ax.hist(scores[labels == 1], bins=bins, alpha=0.6, density=True, label="same speaker")
        ax.hist(scores[labels == 0], bins=bins, alpha=0.6, density=True, label="different speakers")
        ax.axvline(res.threshold, color="k", linestyle="--", linewidth=1, label=f"EER threshold ({res.eer:.1%})")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("cosine similarity")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    path_a, path_b, labels, speakers = read_pairs(args.data / "pairs" / "voice_test.csv")
    clips = sorted(set(path_a) | set(path_b))
    row = {p: i for i, p in enumerate(clips)}
    rows_a, rows_b = np.array([row[p] for p in path_a]), np.array([row[p] for p in path_b])
    print(f"device {device} | {len(labels):,} pairs ({labels.sum():,} same speaker) | {len(clips)} clips | "
          f"{len(speakers)} test speakers")

    t0 = time.time()
    audio = [load_audio(ROOT / p if not Path(p).is_absolute() else Path(p)) for p in clips]
    seconds_of_audio = sum(len(w) for w in audio) / 16_000
    print(f"  loaded {seconds_of_audio / 60:.1f} min of audio in {time.time() - t0:.0f}s")

    results, curves, timings = {}, {}, {}
    for key in args.models:
        t0 = time.time()
        embed = make_embedder(key, device)
        vectors = np.stack([embed(w) for w in audio])
        timings[key] = round(time.time() - t0, 1)
        scores = cosine_scores(vectors, rows_a, rows_b)
        res = compute_eer(scores, labels)
        results[key] = {"eer": res.eer, "far": res.far, "frr": res.frr, "threshold": res.threshold,
                        "frr_at_paper_far": frr_at_far(scores, labels, PAPER["far"]),
                        "far_at_paper_frr": far_at_frr(scores, labels, PAPER["frr"]),
                        "genuine_pairs": res.n_genuine, "impostor_pairs": res.n_impostor, "seconds": timings[key]}
        curves[MODELS[key]] = (scores, res)
        print(f"  {key:<10} EER {res.eer:.2%} | FRR at FAR {PAPER['far']:.0%}: {results[key]['frr_at_paper_far']:.2%} "
              f"| {timings[key]:.0f}s")

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {"date": str(date.today()), "pairs": int(len(labels)), "clips": len(clips), "test_speakers": speakers,
               "audio_minutes": round(seconds_of_audio / 60, 1), "device": device, "paper_table_i": PAPER, **results}
    (args.results / "voice_results.json").write_text(json.dumps(summary, indent=2))

    far_col, frr_col = f"FRR when FAR = {PAPER['far']:.0%}", f"FAR when FRR = {PAPER['frr']:.0%}"
    lines = ["# Voice verification results (Stage 2)", "",
             f"{len(labels):,} pairs ({labels.sum():,} same speaker) from {len(clips)} clips of {len(speakers)} test "
             f"speakers (mini VoxCeleb1; {summary['audio_minutes']} min of audio, clips 4-46 s). "
             f"Generated {summary['date']} by `scripts/evaluate_voice.py`.", "",
             f"| Verifier | EER | FAR at EER | FRR at EER | {far_col} | {frr_col} |", "|---|---|---|---|---|---|"]
    for key, r in results.items():
        lines.append(f"| {MODELS[key]} | {r['eer']:.2%} | {r['far']:.2%} | {r['frr']:.2%} | "
                     f"{r['frr_at_paper_far']:.2%} | {r['far_at_paper_frr']:.2%} |")
    lines += [f"| *Paper, Table I (from literature)* | *crossover {PAPER['crossover']:.0%}* | | | "
              f"*FAR {PAPER['far']:.0%}, FRR {PAPER['frr']:.0%}* | |", "",
              "WeSpeaker was trained on VoxCeleb2 only, whose speakers do not overlap with VoxCeleb1, so it has never "
              "heard these test speakers: this is the fair result. ECAPA was trained on VoxCeleb1+2, which includes "
              "these speakers, so its result is optimistic. With only 10 test speakers, the numbers are a first "
              "estimate: one or two unusual speakers can move them noticeably."]
    (args.results / "voice_results.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'voice_results.md')} and voice_results.json")
    plot(args.results / "voice_scores.png", curves, labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
