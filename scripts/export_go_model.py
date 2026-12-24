"""
Export the trained keystroke model and reference outputs for the Go backend (server/).

The Go server re-implements the model's forward pass (2-layer LSTM + linear head) in plain Go, so it
needs no Python at runtime. This script writes:
    models/keystroke_typenet.json      weights, standardizer, max_len and decision threshold (gitignored)
    server/testdata/parity.json        reference inputs and outputs computed with PyTorch and Python,
                                       used by `go test` to prove the Go code gives the same numbers:
                                         - keystroke embeddings for browser-style samples
                                         - EER / trust / paper trust for many situations (src/trust.py)
                                         - which sets reach the required trust (src/selector.py)

Run from the project root, on a machine that has the trained model:
    python scripts/export_go_model.py
"""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.selector import FACTORS, Selector  # noqa: E402
from src.trust import TrustModel  # noqa: E402
from src.typing_service import Embedder, clean_sample  # noqa: E402


def export_weights(emb: Embedder, threshold: float) -> dict:
    sd = {k: v.detach().cpu().numpy() for k, v in emb.model.state_dict().items()}
    cfg = emb.model.config
    layers = []
    for k in range(cfg["layers"]):
        layers.append({name: sd[f"lstm.{name}_l{k}"].astype(float).round(8).tolist()
                       for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
    return {"config": cfg, "max_len": emb.max_len, "threshold": threshold,
            "keycode_divisor": emb.keycode_divisor,
            "standardizer": {"mean": emb.scaler.mean.tolist(), "std": emb.scaler.std.tolist()},
            "lstm": layers, "head": {"weight": sd["head.weight"].astype(float).round(8).tolist(),
                                     "bias": sd["head.bias"].astype(float).round(8).tolist()}}


def sample(rng, n, hold, gap):
    rows, t = [], 1000.0
    for i in range(n):
        h = max(15.0, rng.normal(hold, 25))
        rows.append([int(rng.choice([16, 32, 8] + list(range(65, 91)))), round(t, 3), round(t + h, 3)])
        t += h + rng.normal(gap, 40)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "keystroke_typenet.pt")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    enrol = json.loads((args.results / "keystroke_enrolment.json").read_text())
    threshold = enrol["results"]["TypeNet-style LSTM (trained)"]["5"]["threshold"]
    emb = Embedder(args.model)
    out = args.model.with_suffix(".json")
    out.write_text(json.dumps(export_weights(emb, threshold)))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    rng = np.random.default_rng(0)
    samples = [sample(rng, int(n), hold, gap) for n, hold, gap in
               ((12, 90, 60), (45, 110, 70), (70, 150, 120), (30, 60, 200), (55, 100, 30))]
    embeddings = emb([clean_sample(s) for s in samples])

    tm = TrustModel.load(args.results / "trust_model.json")
    sel = Selector(tm)
    pyrng = random.Random(1)
    envs = list(tm.m["voice"]["environment_scores"].items())
    contexts = []
    for _ in range(60):
        env, sc = pyrng.choice(envs)
        c = {"device": pyrng.choice(["FD", "PD", "HD"]), "medium": pyrng.choice(["WI", "WL", "CL"]),
             "lux": round(10 ** pyrng.uniform(0, 3.3), 2), "moving": pyrng.random() < 0.3,
             "noise_db": pyrng.choice([30, 40, 55, 60, 62, 65, 70, 75]), "babble": sc["babble"],
             "water_wind": sc["water_wind"], "enrolled": pyrng.choice([1, 2, 3, 5, 7, 10])}
        factors = {f: {"eer": sel.predicted_eer(f, c), "trust": tm.trust(f, c), "paper_trust": tm.paper_trust(f, c)}
                   for f in FACTORS}
        reach = {kind: sel.can_reach(c, kind, 0.05 if kind == "learned" else None) for kind in ("learned", "paper")}
        best = {}
        for kind, guard in (("learned", 0.05), ("paper", None)):
            sets = list(sel._candidates(c, kind, True, guard))
            scored = [(sel.set_trust(s, c, kind) - 0.15 * len(s), sorted(s)) for s in sets
                      if sel.set_trust(s, c, kind) >= sel.required]
            best[kind] = {"score": max(scored)[0], "set": sorted(max(scored)[1])} if scored else None
        contexts.append({"context": c, "factors": factors, "can_reach": reach, "best_first": best})

    parity = {"threshold": threshold, "keystroke": [{"sample": s, "embedding": e.astype(float).round(7).tolist()}
                                                   for s, e in zip(samples, embeddings)],
              "contexts": contexts}
    dest = ROOT / "server" / "testdata" / "parity.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(parity, indent=1))
    print(f"wrote {dest} ({len(samples)} keystroke samples, {len(contexts)} situations)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
