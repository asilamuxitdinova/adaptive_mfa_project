"""
Stage 4: train and evaluate the two context classifiers.

1. Motion (moving vs still) on the smartphone IMU data (8 users, 5 activities, 50 Hz):
   2.56-second windows, random forest, tested **leave-one-user-out** (train on 7 people, test on
   the 8th), so the result holds for people the model has never seen. Compared with a simple rule
   (threshold on how much the acceleration varies). Also reports the 5-activity accuracy.

2. Noise type ("hurts voice" vs "harmless") on the DEMAND clips. The label comes from Stage 3:
   an environment counts as harmful if voice EER at SNR 0 dB (about 65 dB of noise) reached
   --harm-eer (default 2.5%) in results/degradation_voice.json. Tested two ways:
     - time split: same environments, later recordings (noise_train -> noise_test)
     - leave-one-environment-out: the environment being tested was never seen in training,
       which shows whether the model learned *what kind of sound* hurts voice

   Run 1 used hand-made features (they memorized the 17 environments and were at chance on unseen
   ones). Run 2 adds a pretrained AudioSet model (AST, src/audio_tags.py) that already knows sounds
   like speech babble, water and wind, and compares four feature types side by side.

Final models are trained on all data and saved for Stage 6 and the website.

Run from the project root (a few minutes; the AST model, ~350 MB, downloads on the first run):
    python scripts/train_context.py
    python scripts/train_context.py --audio-tagger none     # run 1 only (no download)

Outputs:
    results/context_results.json / .md
    results/context_noise.png          per-environment "harmful" predictions (leave-one-environment-out)
    models/context_motion.joblib, models/context_noise.joblib   (gitignored)
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.context import (MOTION_FEATURE_NAMES, NOISE_FEATURE_NAMES, STEP, WINDOW, accel_magnitude_std,  # noqa: E402
                         load_imu, motion_features, noise_features, windows)

ACTIVITIES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing"]


def show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def forest(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                  random_state=seed)


def binary_report(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    pos, neg = y == 1, y == 0
    rec_pos = float((pred[pos] == 1).mean()) if pos.any() else float("nan")
    rec_neg = float((pred[neg] == 0).mean()) if neg.any() else float("nan")
    return {"accuracy": float((y == pred).mean()), "balanced_accuracy": float(np.nanmean([rec_pos, rec_neg])),
            "recall_positive": rec_pos, "recall_negative": rec_neg, "n": int(len(y))}


def top_features(model, names, k=5):
    order = np.argsort(model.feature_importances_)[::-1][:k]
    return [(names[i], round(float(model.feature_importances_[i]), 3)) for i in order]


# ---------------------------------------------------------------- motion

def motion_dataset(data: Path):
    cache, X, moving, activity, users, baseline = {}, [], [], [], [], []
    resolve = lambda p: ROOT / p if not Path(p).is_absolute() else Path(p)   # noqa: E731
    for seg in read_csv(data / "pairs" / "motion_segments.csv"):
        for key in ("acc_path", "gyro_path"):
            if seg[key] not in cache:
                cache[seg[key]] = load_imu(resolve(seg[key]))
        acc, gyro = cache[seg["acc_path"]], cache[seg["gyro_path"]]
        end = min(int(seg["end_sample"]), len(acc), len(gyro))
        for s in windows(int(seg["start_sample"]), end):
            a, g = acc[s:s + WINDOW], gyro[s:s + WINDOW]
            X.append(motion_features(a, g))
            baseline.append(accel_magnitude_std(a))
            moving.append(int(seg["moving"]))
            activity.append(seg["activity"])
            users.append(seg["user"])
    return np.stack(X), np.array(moving), np.array(activity), np.array(users), np.array(baseline)


def best_threshold(values, labels):
    """Threshold on a single number (moving if value > t) with the best balanced accuracy."""
    cands = np.unique(values)
    scores = [binary_report(labels, (values > t).astype(int))["balanced_accuracy"] for t in cands]
    return float(cands[int(np.argmax(scores))])


def evaluate_motion(data: Path, seed: int):
    X, moving, activity, users, base = motion_dataset(data)
    print(f"motion: {len(X):,} windows of {WINDOW / 50:.2f} s from {len(set(users))} users "
          f"({moving.sum():,} moving, {(moving == 0).sum():,} still)")
    pred_bin, pred_act, pred_base = np.zeros_like(moving), np.empty_like(activity), np.zeros_like(moving)
    per_user = {}
    for u in sorted(set(users), key=int):
        test, train = users == u, users != u
        m = forest(seed).fit(X[train], moving[train])
        pred_bin[test] = m.predict(X[test])
        pred_act[test] = forest(seed).fit(X[train], activity[train]).predict(X[test])
        t = best_threshold(base[train], moving[train])
        pred_base[test] = (base[test] > t).astype(int)
        per_user[u] = binary_report(moving[test], pred_bin[test])["accuracy"]
    labels = [a for a in ACTIVITIES if a in set(activity)]
    confusion = [[int(((activity == t) & (pred_act == p)).sum()) for p in labels] for t in labels]
    final = forest(seed).fit(X, moving)
    result = {"windows": int(len(X)), "users": len(set(users)), "window_seconds": WINDOW / 50,
              "step_seconds": STEP / 50,
              "random_forest": binary_report(moving, pred_bin),
              "rule_baseline": binary_report(moving, pred_base),
              "activity_accuracy": float((pred_act == activity).mean()),
              "activity_labels": labels, "activity_confusion": confusion,
              "per_user_accuracy": per_user, "top_features": top_features(final, MOTION_FEATURE_NAMES)}
    rf, rb = result["random_forest"], result["rule_baseline"]
    print(f"  random forest: accuracy {rf['accuracy']:.2%} (moving recall {rf['recall_positive']:.2%}, "
          f"still recall {rf['recall_negative']:.2%}) | rule: {rb['accuracy']:.2%} | "
          f"5 activities: {result['activity_accuracy']:.2%}")
    return result, final


# ---------------------------------------------------------------- noise type

def harmful_environments(path: Path, snr: float, eer_limit: float):
    rows = json.loads(path.read_text())["results"]
    eer = {r["environment"]: r["eer"] for r in rows if r["snr_db"] == snr}
    if not eer:
        raise SystemExit(f"no results at SNR {snr} dB in {show(path)}; run scripts/degrade_voice.py first")
    return {e for e, v in eer.items() if v >= eer_limit}, eer


VARIANTS = {
    "handmade": "Hand-made features + random forest (run 1)",
    "audioset_classes": "AudioSet class probabilities + logistic regression (run 2, main)",
    "audioset_embedding": "AudioSet embedding + logistic regression",
    "audioset_groups": "AudioSet sound groups only (babble, water/wind) + logistic regression",
}
MAIN_VARIANT = "audioset_classes"      # chosen before seeing results, so the headline is not cherry-picked


def logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))


def evaluate_variant(X, y, env, is_test, make_model):
    """Time split (train rows -> test rows) and leave-one-environment-out on all rows."""
    time_pred = make_model().fit(X[~is_test], y[~is_test]).predict(X[is_test])
    loeo = np.zeros_like(y)
    for e in sorted(set(env)):
        test = env == e
        train_y = y[~test]
        loeo[test] = make_model().fit(X[~test], train_y).predict(X[test]) if len(set(train_y)) == 2 else train_y[0]
    return {"time_split": binary_report(y[is_test], time_pred), "leave_one_environment_out": binary_report(y, loeo),
            "predicted_harmful_share": {e: float(loeo[env == e].mean()) for e in sorted(set(env))}}


def evaluate_noise(data: Path, degradation: Path, snr: float, eer_limit: float, seed: int, tagger_name: str, device):
    from src.verifiers.voice import load_audio
    harmful, eer = harmful_environments(degradation, snr, eer_limit)
    resolve = lambda p: ROOT / p if not Path(p).is_absolute() else Path(p)   # noqa: E731
    rows = read_csv(data / "pairs" / "noise_train.csv") + read_csv(data / "pairs" / "noise_test.csv")
    n_train = len(read_csv(data / "pairs" / "noise_train.csv"))
    is_test = np.arange(len(rows)) >= n_train
    env = np.array([r["environment"] for r in rows])
    y = np.array([int(e in harmful) for e in env])
    desc = {r["environment"]: r["description"] for r in rows}
    print(f"noise: {n_train} train + {len(rows) - n_train} test clips from {len(desc)} environments; "
          f"harmful (voice EER >= {eer_limit:.1%} at SNR {snr:g} dB): {', '.join(desc[e] for e in sorted(harmful))}")
    audio = [load_audio(resolve(r["path"])) for r in rows]

    features = {"handmade": (np.stack([noise_features(w) for w in audio]), lambda: forest(seed), NOISE_FEATURE_NAMES)}
    group_means = {}
    if tagger_name == "ast":
        from src.audio_tags import AudioTagger, group_scores
        tagger = AudioTagger(device)
        probs, embs = tagger(audio)
        groups = group_scores(probs, tagger.labels)
        logit = np.log(np.clip(probs, 1e-6, 1 - 1e-6) / (1 - np.clip(probs, 1e-6, 1 - 1e-6)))
        features["audioset_classes"] = (logit, logistic, tagger.labels)
        features["audioset_embedding"] = (embs, logistic, None)
        features["audioset_groups"] = (np.stack([groups["babble"], groups["water_wind"]], 1), logistic,
                                       ["babble", "water_wind"])
        top = np.argsort(probs.mean(axis=0))[::-1]
        for e in sorted(set(env)):
            m = probs[env == e].mean(axis=0)
            group_means[e] = {"babble": float(groups["babble"][env == e].mean()),
                              "water_wind": float(groups["water_wind"][env == e].mean()),
                              "top_classes": [(tagger.labels[i], round(float(m[i]), 3)) for i in np.argsort(m)[::-1][:3]]}
        print(f"  AudioSet tagger: {probs.shape[1]} classes; most common overall: "
              f"{', '.join(tagger.labels[i] for i in top[:5])}")

    variants = {}
    for name, (X, make_model, _) in features.items():
        variants[name] = evaluate_variant(X, y, env, is_test, make_model)
        ts, lo = variants[name]["time_split"], variants[name]["leave_one_environment_out"]
        print(f"  {name:<19} time split {ts['balanced_accuracy']:.2%} | unseen environment: balanced accuracy "
              f"{lo['balanced_accuracy']:.2%} (harmful recall {lo['recall_positive']:.2%}, "
              f"harmless recall {lo['recall_negative']:.2%})")
    main = MAIN_VARIANT if MAIN_VARIANT in features else "handmade"
    X, make_model, names = features[main]
    final = make_model().fit(X, y)
    per_env = {e: {"description": desc[e], "harmful": e in harmful, "voice_eer": eer.get(e),
                   **{f"predicted_{v}": variants[v]["predicted_harmful_share"][e] for v in variants},
                   **group_means.get(e, {})} for e in sorted(set(env))}
    result = {"harm_snr_db": snr, "harm_eer_limit": eer_limit, "harmful_environments": sorted(harmful),
              "clips": int(len(y)), "tagger": tagger_name, "main_variant": main, "variants": variants,
              "per_environment": per_env,
              "top_features": top_features(final, names) if hasattr(final, "feature_importances_") else []}
    return result, {"model": final, "variant": main, "features": names}


def plot_noise(path, noise):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    envs = sorted(noise["per_environment"].items(), key=lambda kv: -(kv[1]["voice_eer"] or 0))
    shown = [v for v in ("handmade", noise["main_variant"]) if v in noise["variants"]]
    shown = list(dict.fromkeys(shown))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(envs))
    width = 0.8 / len(shown)
    for k, v in enumerate(shown):
        ax.bar(x + (k - (len(shown) - 1) / 2) * width, [100 * e[f"predicted_{v}"] for _, e in envs], width,
               label=VARIANTS[v], alpha=0.85)
    for i, (_, e) in enumerate(envs):
        if e["harmful"]:
            ax.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.07)
    ax.set_xticks(x, [e["description"] for _, e in envs], rotation=60, ha="right")
    ax.set_ylabel("clips predicted 'hurts voice' (%)")
    ax.set_title("Noise type on unseen environments (red background = hurts voice in Stage 3)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"  wrote {show(path)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--degradation", type=Path, default=ROOT / "results" / "degradation_voice.json")
    parser.add_argument("--harm-snr", type=float, default=0.0, help="SNR (dB) at which harm is judged")
    parser.add_argument("--harm-eer", type=float, default=0.025, help="voice EER that counts as harmful")
    parser.add_argument("--audio-tagger", choices=("ast", "none"), default="ast",
                        help="pretrained AudioSet model for run 2's noise features (none = hand-made features only)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import joblib
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    motion, motion_model = evaluate_motion(args.data, args.seed)
    noise, noise_model = evaluate_noise(args.data, args.degradation, args.harm_snr, args.harm_eer, args.seed,
                                        args.audio_tagger, device)

    args.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": motion_model, "features": MOTION_FEATURE_NAMES, "window": WINDOW, "rate": 50,
                 "classes": {0: "still", 1: "moving"}}, args.models / "context_motion.joblib")
    joblib.dump({**noise_model, "rate": 16_000, "tagger": noise["tagger"],
                 "classes": {0: "harmless for voice", 1: "hurts voice"}, "harmful_environments": noise["harmful_environments"]},
                args.models / "context_noise.joblib")

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {"date": str(date.today()), "motion": motion, "noise": noise}
    (args.results / "context_results.json").write_text(json.dumps(summary, indent=2))
    rf, rb = motion["random_forest"], motion["rule_baseline"]
    labels = motion["activity_labels"]
    lines = ["# Context sensing results (Stage 4)", "",
             f"Generated {summary['date']} by `scripts/train_context.py`.", "",
             f"## Motion: moving vs still ({motion['windows']:,} windows of {motion['window_seconds']:.2f} s, "
             f"{motion['users']} users, leave-one-user-out)", "",
             "| Classifier | Accuracy | Balanced accuracy | Moving recall | Still recall |", "|---|---|---|---|---|",
             f"| Random forest ({len(MOTION_FEATURE_NAMES)} features) | {rf['accuracy']:.2%} | {rf['balanced_accuracy']:.2%} | "
             f"{rf['recall_positive']:.2%} | {rf['recall_negative']:.2%} |",
             f"| Rule: acceleration variation > threshold | {rb['accuracy']:.2%} | {rb['balanced_accuracy']:.2%} | "
             f"{rb['recall_positive']:.2%} | {rb['recall_negative']:.2%} |", "",
             f"Five activities (random forest): accuracy {motion['activity_accuracy']:.2%}. Confusion "
             "(rows = true, columns = predicted):", "",
             "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    lines += [f"| {t} | " + " | ".join(str(c) for c in row) + " |" for t, row in zip(labels, motion["activity_confusion"])]
    lines += ["", "Per-user accuracy (moving vs still): " +
              ", ".join(f"user {u}: {a:.1%}" for u, a in motion["per_user_accuracy"].items()), "",
              f"## Noise type: hurts voice or not ({noise['clips']:,} clips, 17 DEMAND environments)", "",
              f"Harmful = voice EER at SNR {noise['harm_snr_db']:g} dB of at least {noise['harm_eer_limit']:.1%} in "
              f"Stage 3: {', '.join(noise['per_environment'][e]['description'] for e in noise['harmful_environments'])}. "
              "Balanced accuracy: 50% = chance.", "",
              "| Features | Time split (same places) | Unseen environment | Harmful recall (unseen) | "
              "Harmless recall (unseen) |", "|---|---|---|---|---|"]
    for v, r in noise["variants"].items():
        ts, lo = r["time_split"], r["leave_one_environment_out"]
        lines.append(f"| {VARIANTS[v]} | {ts['balanced_accuracy']:.2%} | **{lo['balanced_accuracy']:.2%}** | "
                     f"{lo['recall_positive']:.2%} | {lo['recall_negative']:.2%} |")
    cols = list(noise["variants"])
    has_groups = any("babble" in e for e in noise["per_environment"].values())
    lines += ["", "Share of clips predicted 'hurts voice' when the environment was never seen in training:", "",
              "| Environment | Voice EER at SNR 0 dB | Harmful | " + " | ".join(cols) +
              (" | AudioSet: babble | AudioSet: water/wind | Top AudioSet classes |" if has_groups else " |"),
              "|---|---|---|" + "---|" * len(cols) + ("---|---|---|" if has_groups else "")]
    for e, v in sorted(noise["per_environment"].items(), key=lambda kv: -(kv[1]["voice_eer"] or 0)):
        row = (f"| {v['description']} | {v['voice_eer']:.2%} | {'yes' if v['harmful'] else 'no'} | " +
               " | ".join(f"{v[f'predicted_{c}']:.0%}" for c in cols) + " |")
        if has_groups:
            row += (f" {v['babble']:.2f} | {v['water_wind']:.2f} | " +
                    ", ".join(f"{n} ({p:.2f})" for n, p in v["top_classes"]) + " |")
        lines.append(row)
    lines += ["", "Most useful motion features: " + ", ".join(f"`{n}`" for n, _ in motion["top_features"]) + "."]
    (args.results / "context_results.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'context_results.md')}, context_results.json and models in {show(args.models)}")
    plot_noise(args.results / "context_noise.png", noise)
    return 0


if __name__ == "__main__":
    sys.exit(main())
