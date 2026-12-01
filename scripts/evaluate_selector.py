"""
Stage 6: compare factor-selection strategies on real measured error rates.

Simulates many login sessions (8 authentication triggers each) in randomly drawn situations:
device and network, light (1-2000 lux), motion, one of the 17 DEMAND noise environments at one of
the Stage 3 noise levels, and how many keystroke sentences the user enrolled. At each trigger each
strategy (src/selector.py) picks a set of factors, and the outcome is scored with the error rates
**measured** in that situation:
  - genuine user gets in    = product of (1 - EER) over the chosen factors
  - impostor gets in        = product of EER over the chosen factors
    (zero-effort impostor, each verifier at its EER threshold, factors assumed independent)
Voice outcomes use the measured Stage 3 EER for that exact environment and level, while the learned
selector only sees what a phone could measure (noise level + AudioSet babble score), so its
voice-model errors count against it.

Run from the project root (CPU, under a minute):
    python scripts/evaluate_selector.py

Outputs:
    results/selector_results.json / .md   overall and per-situation comparison, demo scenario walkthrough
    results/selector_comparison.png       chart of the main metrics
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.selector import MAX_EER, Selector  # noqa: E402
from src.trust import TrustModel  # noqa: E402

STRATEGIES = {"learned_guarded": "Adaptive, learned trust + EER <= 5% guard (ours)",
              "learned_adaptive": "Adaptive, learned trust", "paper_adaptive": "Adaptive, paper's trust + rules",
              "optimal": "Optimal (static)", "random": "Random"}
SHORT = {"learned_guarded": "Ours:\nlearned +\n5% guard", "learned_adaptive": "Learned,\nno guard",
         "paper_adaptive": "Paper's\nmethod", "optimal": "Optimal\n(static)", "random": "Random"}
DEVICE_MIX = {"FD": (0.25, {"WI": 0.6, "WL": 0.4}), "PD": (0.30, {"WL": 0.8, "CL": 0.2}),
              "HD": (0.45, {"WL": 0.5, "CL": 0.5})}
MOVING_P = {"FD": 0.0, "PD": 0.05, "HD": 0.35}
LEVELS, LEVEL_P = [35, 45, 55, 60, 65, 70], [0.30, 0.20, 0.15, 0.12, 0.12, 0.11]
ENROLLED, ENROLLED_P = [1, 2, 5, 7, 10], [0.15, 0.15, 0.30, 0.20, 0.20]
FINGERPRINT_EER = 0.02          # paper's Table I value; no public data to measure it

SCENARIOS = [   # the Step 1 demo's scenarios, given a DEMAND environment for their noise
    dict(device="FD", medium="WI", lux=400, noise_db=35, env="OOFFICE", moving=False, note="office desk"),
    dict(device="FD", medium="WI", lux=400, noise_db=35, env="OOFFICE", moving=False, note="same office, re-check"),
    dict(device="PD", medium="WL", lux=50, noise_db=45, env="DLIVING", moving=False, note="dark room"),
    dict(device="PD", medium="WL", lux=300, noise_db=70, env="PCAFETER", moving=False, note="noisy cafe"),
    dict(device="HD", medium="CL", lux=800, noise_db=70, env="STRAFFIC", moving=True, note="walking outside"),
    dict(device="HD", medium="CL", lux=800, noise_db=70, env="STRAFFIC", moving=True, note="still walking, re-check"),
    dict(device="HD", medium="WL", lux=20, noise_db=35, env="DLIVING", moving=False, note="bedroom at night"),
    dict(device="FD", medium="WI", lux=400, noise_db=35, env="OOFFICE", moving=False, note="back at the office"),
]


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


class Truth:
    """Measured EER of each factor in a situation (what actually happens)."""

    def __init__(self, tm: TrustModel, voice_rows):
        self.tm = tm
        self.voice = {(r["environment"], r["ambient_db"]): r["eer"] for r in voice_rows if r["environment"] != "clean"}
        self.voice_clean = next(r["eer"] for r in voice_rows if r["environment"] == "clean")

    def eer(self, factor, ctx):
        if factor == "Face":
            return self.tm.face_eer(ctx["lux"], ctx["moving"])
        if factor == "Voice":
            return self.voice.get((ctx["env"], float(ctx["noise_db"])), self.voice_clean)
        if factor == "Keystroke":
            return self.tm.keystroke_eer(ctx["enrolled"])
        return FINGERPRINT_EER


def draw_lux(rng):
    u = rng.random()
    lo, hi = (100, 2000) if u < 0.60 else (10, 100) if u < 0.85 else (1, 10)
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def draw_session(rng, scores, n=8):
    device = rng.choices(list(DEVICE_MIX), [v[0] for v in DEVICE_MIX.values()])[0]
    media = DEVICE_MIX[device][1]
    enrolled = rng.choices(ENROLLED, ENROLLED_P)[0]
    session = []
    for _ in range(n):
        env = rng.choice(sorted(scores))
        session.append(dict(device=device, medium=rng.choices(list(media), list(media.values()))[0],
                            lux=draw_lux(rng), moving=rng.random() < MOVING_P[device], env=env,
                            noise_db=float(rng.choices(LEVELS, LEVEL_P)[0]), babble=scores[env]["babble"],
                            water_wind=scores[env]["water_wind"], enrolled=enrolled))
    return session


def situation(ctx):
    tags = []
    if ctx["lux"] < 10:
        tags.append("dark (< 10 lux)")
    elif ctx["lux"] < 100:
        tags.append("dim (10-100 lux)")
    if ctx["noise_db"] >= 65:
        tags.append("loud (>= 65 dB)")
    if ctx["moving"]:
        tags.append("walking")
    return tags or ["good conditions"]


def outcome(factors, ctx, truth, tm):
    e = np.array([truth.eer(f, ctx) for f in factors]) if factors else np.array([0.5])
    true_trust = min(tm.m.get("u_max", 3.97), sum(tm.preference(f, ctx["device"], ctx["medium"]) *
                                                  tm.accuracy_weight(truth.eer(f, ctx)) for f in factors))
    return {"genuine": float(np.prod(1 - e)), "impostor": float(np.prod(e)), "size": len(factors),
            "failing": bool((e >= 0.2).any()), "true_trust": true_trust}


def run(sel, truth, sessions, seed):
    rng = random.Random(seed + 1)
    stats = {s: defaultdict(list) for s in STRATEGIES}
    by_situation = {s: defaultdict(lambda: defaultdict(list)) for s in STRATEGIES}
    for session in sessions:
        previous = {"learned_guarded": (), "learned_adaptive": (), "paper_adaptive": ()}
        last = {s: None for s in STRATEGIES}
        for ctx in session:
            picks = {}
            for name, kind, guard in (("learned_guarded", "learned", MAX_EER), ("learned_adaptive", "learned", None),
                                      ("paper_adaptive", "paper", None)):
                picks[name], ok = sel.adaptive(ctx, previous[name], rng, kind, guard)
                stats[name]["insufficient"].append(not ok)
                reachable = ok or sel.can_reach(ctx, kind, guard)
                stats[name]["no_set"].append(not reachable)              # no set at all reaches the target
                stats[name]["repeat_only"].append(not ok and reachable)  # only the previous set would
                previous[name] = picks[name]
            picks["optimal"], picks["random"] = sel.optimal(ctx), sel.random(ctx, rng)
            for s, factors in picks.items():
                o = outcome(factors, ctx, truth, sel.tm)
                for k, v in o.items():
                    stats[s][k].append(v)
                stats[s]["repeat"].append(last[s] is not None and set(factors) == set(last[s]))
                last[s] = factors
                for tag in situation(ctx):
                    for k in ("genuine", "impostor", "size"):
                        by_situation[s][tag][k].append(o[k])
    summary = {}
    for s, st in stats.items():
        summary[s] = {"genuine_pass": float(np.mean(st["genuine"])), "impostor_accept": float(np.mean(st["impostor"])),
                      "mean_factors": float(np.mean(st["size"])), "failing_factor_rate": float(np.mean(st["failing"])),
                      "repeat_rate": float(np.mean(st["repeat"])), "mean_true_trust": float(np.mean(st["true_trust"])),
                      "insufficient_rate": float(np.mean(st["insufficient"])) if st["insufficient"] else None,
                      "no_set_rate": float(np.mean(st["no_set"])) if st["no_set"] else None,
                      "repeat_only_rate": float(np.mean(st["repeat_only"])) if st["repeat_only"] else None,
                      "by_situation": {tag: {k: float(np.mean(v)) for k, v in d.items()} | {"n": len(d["genuine"])}
                                       for tag, d in by_situation[s].items()}}
    return summary


def walkthrough(sel, truth, scores, seed):
    rng = random.Random(seed + 2)
    previous, rows = {"learned": (), "paper": ()}, []     # walkthrough: guarded learned vs paper
    for ctx in SCENARIOS:
        sc = scores.get(ctx["env"], {"babble": 0.03, "water_wind": 0.0})    # unknown environment: neutral background
        ctx = {**ctx, "babble": sc["babble"], "water_wind": sc["water_wind"],
               "enrolled": 5}
        row = {"note": ctx["note"], "context": {k: ctx[k] for k in ("device", "medium", "lux", "noise_db", "env", "moving")}}
        for kind in ("learned", "paper"):
            picks, ok = sel.adaptive(ctx, previous[kind], rng, kind, MAX_EER if kind == "learned" else None)
            previous[kind] = picks
            o = outcome(picks, ctx, truth, sel.tm)
            row[kind] = {"factors": list(picks), "reached_required": ok, "genuine": o["genuine"],
                         "impostor": o["impostor"], "eers": {f: truth.eer(f, ctx) for f in picks}}
        rows.append(row)
    return rows


def plot(path, summary):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = list(STRATEGIES)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    metrics = [("genuine_pass", "Genuine user gets in (%)", 100, "{:.2f}%"),
               ("impostor_accept", "Impostor gets in (%)", 100, "{:.3f}%"), ("mean_factors", "Factors per login", 1, "{:.2f}")]
    for ax, (key, title, scale, fmt) in zip(axes, metrics):
        vals = [scale * summary[n][key] for n in names]
        bars = ax.bar([SHORT[n] for n in names], vals,
                      color=["tab:green", "tab:olive", "tab:orange", "tab:grey", "tab:red"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(85, 100)                                  # differences are a few points: zoom in
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--sessions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tm = TrustModel.load(args.results / "trust_model.json")
    voice_rows = json.loads((args.results / "degradation_voice.json").read_text())["results"]
    scores = tm.m["voice"]["environment_scores"]
    truth, sel = Truth(tm, voice_rows), Selector(tm)
    rng = random.Random(args.seed)
    sessions = [draw_session(rng, scores) for _ in range(args.sessions)]
    summary = run(sel, truth, sessions, args.seed)
    scenes = walkthrough(sel, truth, scores, args.seed)
    for s, r in summary.items():
        print(f"  {s:<17} genuine {r['genuine_pass']:.2%} | impostor {r['impostor_accept']:.4%} | "
              f"factors {r['mean_factors']:.2f} | failing factor {r['failing_factor_rate']:.1%} | "
              f"repeats {r['repeat_rate']:.1%}")

    args.results.mkdir(parents=True, exist_ok=True)
    out = {"date": str(date.today()), "sessions": args.sessions, "triggers": args.sessions * 8,
           "strategies": STRATEGIES, "summary": summary, "scenarios": scenes}
    (args.results / "selector_results.json").write_text(json.dumps(out, indent=2))

    lines = ["# Adaptive selector on measured error rates (Stage 6)", "",
             f"{args.sessions:,} simulated sessions x 8 logins = {out['triggers']:,} logins in random situations. "
             "Outcomes use the error rates measured in Stages 2-4 for each situation; impostor = zero-effort, "
             f"factors independent, each at its EER threshold. Generated {out['date']} by `scripts/evaluate_selector.py`.", "",
             "| Strategy | Genuine user gets in | Impostor gets in | Factors per login | Used a failing factor "
             "(EER >= 20%) | Same set twice in a row | No set reaches trust 2.5 | Only a repeat reaches 2.5 |",
             "|---|---|---|---|---|---|---|---|"]
    for s, r in summary.items():
        rate = lambda k: f"{r[k]:.1%}" if r.get(k) is not None else "n/a"   # noqa: E731
        lines.append(f"| {STRATEGIES[s]} | {r['genuine_pass']:.2%} | {r['impostor_accept']:.4%} | {r['mean_factors']:.2f} | "
                     f"{r['failing_factor_rate']:.1%} | {r['repeat_rate']:.1%} | {rate('no_set_rate')} | "
                     f"{rate('repeat_only_rate')} |")
    tags = ["good conditions", "dim (10-100 lux)", "dark (< 10 lux)", "loud (>= 65 dB)", "walking"]
    lines += ["", "**Genuine user gets in, by situation** (a login can be in several groups):", "",
              "| Strategy | " + " | ".join(f"{t} (n={summary['random']['by_situation'].get(t, {}).get('n', 0):,})"
                                          for t in tags) + " |", "|---|" + "---|" * len(tags)]
    for s, r in summary.items():
        lines.append(f"| {STRATEGIES[s]} | " + " | ".join(
            f"{r['by_situation'][t]['genuine']:.2%}" if t in r["by_situation"] else "-" for t in tags) + " |")
    lines += ["", "**Impostor gets in, by situation:**", "", "| Strategy | " + " | ".join(tags) + " |",
              "|---|" + "---|" * len(tags)]
    for s, r in summary.items():
        lines.append(f"| {STRATEGIES[s]} | " + " | ".join(
            f"{r['by_situation'][t]['impostor']:.4%}" if t in r["by_situation"] else "-" for t in tags) + " |")
    lines += ["", "## The Step 1 demo scenarios, now with measured numbers", "",
              "| Trigger | Situation | Paper's method picks | Genuine in | Learned + guard picks | Genuine in |",
              "|---|---|---|---|---|---|"]
    for i, row in enumerate(scenes, 1):
        c = row["context"]
        desc = f"{row['note']}: {c['device']}/{c['medium']}, {c['lux']} lux, {c['noise_db']} dB ({c['env']}){', walking' if c['moving'] else ''}"
        cell = lambda k: " + ".join(f"{f} ({row[k]['eers'][f]:.1%})" for f in row[k]["factors"]) + ("" if row[k]["reached_required"] else " ⚠ below 2.5")  # noqa: E731
        lines.append(f"| t{i} | {desc} | {cell('paper')} | {row['paper']['genuine']:.1%} | {cell('learned')} | "
                     f"{row['learned']['genuine']:.1%} |")
    lines += ["", "In brackets: the factor's measured EER in that situation."]
    (args.results / "selector_results.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'selector_results.md')} and selector_results.json")
    plot(args.results / "selector_comparison.png", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
