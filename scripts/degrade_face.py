"""
Stage 3: how face verification degrades in low light and with motion blur.

Uses LFW's 6,000 pairs and the pretrained FaceNet from Stage 2. The enrolment photo (first of
each pair) stays clean; the login photo (second) is degraded:
  - light: the scene lit at 1000, 300, 100, 30, 10, 3 and 1 lux (phone auto-brightens, so dark
    photos come out noisy); LFW photos are taken as a 300-lux scene (see src/degrade.py)
  - blur: horizontal motion blur of 0-25 pixels (the phone or the user moving)
For each condition: EER, FRR at the paper's FAR of 1%, and how often MTCNN still finds a face.

Run from the project root (GPU recommended, ~1 minute per condition):
    python scripts/degrade_face.py
    python scripts/degrade_face.py --lux 300 10 1 --blur 0 10     # quick subset

Outputs:
    results/degradation_face.json / .md     numbers per condition
    results/degradation_face.png            EER vs light and vs blur
    results/degradation_face_examples.png   one login photo under each condition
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

from src.degrade import REFERENCE_LUX, low_light, motion_blur  # noqa: E402
from src.metrics import compute_eer, frr_at_far  # noqa: E402
from src.verifiers.face import FaceEmbedder, cosine_scores  # noqa: E402

PAPER = {"far": 0.01, "frr": 0.20, "light_lux": (100, 1000)}   # Table I / usability: face needs 100-1000 lux


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_pairs(path: Path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["path_a"] for r in rows], [r["path_b"] for r in rows], np.array([int(r["label"]) for r in rows])


def conditions(lux_levels, blur_levels):
    """(kind, level, transform) for each condition; transform(index, img) -> img."""
    out = [("clean", 0, None)]
    for k, lux in enumerate(lux_levels):
        out.append(("light", lux, lambda i, img, lux=lux, k=k: low_light(img, lux, np.random.default_rng([k, i]))))
    for b in blur_levels:
        out.append(("blur", b, lambda i, img, b=b: motion_blur(img, b)))
    return out


def examples(path, image_path, conds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError:
        return
    img = np.asarray(Image.open(image_path).convert("RGB"))
    fig, axes = plt.subplots(1, len(conds), figsize=(1.6 * len(conds), 2.0))
    for ax, (kind, level, transform) in zip(axes, conds):
        ax.imshow(transform(0, img) if transform else img)
        ax.set_title("original" if kind == "clean" else f"{level} lux" if kind == "light" else f"blur {level}px",
                     fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def plot(path, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    light = sorted((r for r in rows if r["condition"] == "light"), key=lambda r: r["level"])
    if light:
        a.plot([r["level"] for r in light], [100 * r["eer"] for r in light], marker="o", label="EER")
        a.plot([r["level"] for r in light], [100 * (1 - r["face_found"]) for r in light], marker="s", linestyle=":",
               label="no face found")
        a.axvspan(*PAPER["light_lux"], color="green", alpha=0.08, label="paper: face needs 100-1000 lux")
        a.set_xscale("log")
        a.set_xlabel("scene light (lux, log scale)")
        a.set_ylabel("%")
        a.set_title("Face: low light (login photo)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    blur = sorted((r for r in rows if r["condition"] == "blur"), key=lambda r: r["level"])
    if blur:
        b.plot([r["level"] for r in blur], [100 * r["eer"] for r in blur], marker="o", label="EER")
        b.plot([r["level"] for r in blur], [100 * (1 - r["face_found"]) for r in blur], marker="s", linestyle=":",
               label="no face found")
        b.set_xlabel("motion blur (pixels, 250-pixel photo)")
        b.set_title("Face: motion blur (login photo)")
        b.legend(fontsize=8)
        b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--lux", type=float, nargs="*", default=[1000, 300, 100, 30, 10, 3, 1])
    parser.add_argument("--blur", type=int, nargs="*", default=[3, 6, 10, 15, 25])
    parser.add_argument("--weights", default="vggface2", choices=("vggface2", "none"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    path_a, path_b, labels = read_pairs(args.data / "pairs" / "face_test.csv")
    resolve = lambda p: ROOT / p if not Path(p).is_absolute() else Path(p)   # noqa: E731
    enrol, login = sorted(set(path_a)), sorted(set(path_b))
    rows_a = np.array([{p: i for i, p in enumerate(enrol)}[p] for p in path_a])
    login_row = {p: i for i, p in enumerate(login)}
    rows_b = np.array([login_row[p] for p in path_b])
    print(f"device {device} | {len(labels):,} pairs | {len(enrol):,} enrolment + {len(login):,} login photos")

    embedder = FaceEmbedder(device, pretrained=None if args.weights == "none" else args.weights)
    enrol_emb = embedder.embed_files([resolve(p) for p in enrol], args.batch_size, progress=False).embeddings
    conds = conditions(args.lux, args.blur)
    results = []
    for kind, level, transform in conds:
        t0 = time.time()
        emb = embedder.embed_files([resolve(p) for p in login], args.batch_size, progress=False, transform=transform)
        scores = (enrol_emb[rows_a] * emb.embeddings[rows_b]).sum(axis=1)
        res = compute_eer(scores, labels)
        row = {"condition": kind, "level": level, "eer": res.eer, "threshold": res.threshold,
               "frr_at_paper_far": frr_at_far(scores, labels, PAPER["far"]),
               "face_found": float(emb.detected.mean()), "seconds": round(time.time() - t0, 1)}
        results.append(row)
        label = "original" if kind == "clean" else f"{level:g} lux" if kind == "light" else f"blur {level}px"
        print(f"  {label:<10} EER {res.eer:6.2%} | FRR at FAR 1%: {row['frr_at_paper_far']:6.2%} | "
              f"face found {row['face_found']:6.2%} | {row['seconds']:.0f}s", flush=True)

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {"date": str(date.today()), "pairs": int(len(labels)), "login_photos": len(login),
               "reference_lux": REFERENCE_LUX, "paper": PAPER, "conditions": results}
    (args.results / "degradation_face.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Face verification under bad conditions (Stage 3)", "",
             f"LFW's {len(labels):,} pairs; the enrolment photo stays clean and the login photo is degraded. "
             f"Pretrained FaceNet (VGGFace2). LFW photos are treated as a {REFERENCE_LUX:g}-lux scene; darker scenes "
             "are simulated with photon and sensor noise after the phone brightens the picture (see `src/degrade.py`). "
             f"Generated {summary['date']} by `scripts/degrade_face.py`.", "",
             "| Condition | EER | FRR when FAR = 1% | Face found |", "|---|---|---|---|"]
    for r in results:
        name = ("Original photo" if r["condition"] == "clean" else f"{r['level']:g} lux" if r["condition"] == "light"
                else f"Motion blur {r['level']} px")
        lines.append(f"| {name} | {r['eer']:.2%} | {r['frr_at_paper_far']:.2%} | {r['face_found']:.2%} |")
    lines += ["", "Paper (Table I and usability notes): face FAR 1%, FRR 20%; needs 100-1000 lux and a still user."]
    (args.results / "degradation_face.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'degradation_face.md')} and degradation_face.json")
    plot(args.results / "degradation_face.png", results)
    examples(args.results / "degradation_face_examples.png", resolve(login[0]), conds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
