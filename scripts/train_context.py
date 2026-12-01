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

Final models are trained on all data and saved for Stage 6 and the website.

Run from the project root (CPU, under a minute):
    python scripts/train_context.py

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


def evaluate_noise(data: Path, degradation: Path, snr: float, eer_limit: float, seed: int):
    from src.verifiers.voice import load_audio
    harmful, eer = harmful_environments(degradation, snr, eer_limit)
    resolve = lambda p: ROOT / p if not Path(p).is_absolute() else Path(p)   # noqa: E731
    rows = {split: read_csv(data / "pairs" / f"noise_{split}.csv") for split in ("train", "test")}
    feats = {split: np.stack([noise_features(load_audio(resolve(r["path"]))) for r in rs]) for split, rs in rows.items()}
    env = {split: np.array([r["environment"] for r in rs]) for split, rs in rows.items()}
    y = {split: np.array([int(e in harmful) for e in env[split]]) for split in rows}
    desc = {r["environment"]: r["description"] for rs in rows.values() for r in rs}
    print(f"noise: {len(env['train'])} train + {len(env['test'])} test clips from {len(desc)} environments; "
          f"harmful (voice EER >= {eer_limit:.1%} at SNR {snr:g} dB): {', '.join(desc[e] for e in sorted(harmful))}")

    time_pred = forest(seed).fit(feats["train"], y["train"]).predict(feats["test"])
    X_all, y_all = np.concatenate([feats["train"], feats["test"]]), np.concatenate([y["train"], y["test"]])
    env_all = np.concatenate([env["train"], env["test"]])
    loeo_pred, loeo_prob = np.zeros_like(y_all), np.zeros(len(y_all))
    for e in sorted(set(env_all)):
        test = env_all == e
        m = forest(seed).fit(X_all[~test], y_all[~test])
        if len(m.classes_) == 2:
            loeo_prob[test] = m.predict_proba(X_all[test])[:, 1]
        else:
            loeo_prob[test] = float(m.classes_[0])
        loeo_pred[test] = (loeo_prob[test] >= 0.5).astype(int)
    per_env = {e: {"description": desc[e], "harmful": e in harmful, "voice_eer": eer.get(e),
                   "predicted_harmful_share": float(loeo_pred[env_all == e].mean())} for e in sorted(set(env_all))}
    final = forest(seed).fit(X_all, y_all)
    result = {"harm_snr_db": snr, "harm_eer_limit": eer_limit, "harmful_environments": sorted(harmful),
              "clips": int(len(y_all)), "time_split": binary_report(y["test"], time_pred),
              "leave_one_environment_out": binary_report(y_all, loeo_pred),
              "per_environment": per_env, "top_features": top_features(final, NOISE_FEATURE_NAMES)}
    ts, lo = result["time_split"], result["leave_one_environment_out"]
    print(f"  time split: accuracy {ts['accuracy']:.2%} | leave-one-environment-out: accuracy {lo['accuracy']:.2%} "
          f"(harmful recall {lo['recall_positive']:.2%}, harmless recall {lo['recall_negative']:.2%})")
    return result, final


def plot_noise(path, noise):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    envs = sorted(noise["per_environment"].items(), key=lambda kv: -(kv[1]["voice_eer"] or 0))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([v["description"] for _, v in envs], [100 * v["predicted_harmful_share"] for _, v in envs],
           color=["tab:red" if v["harmful"] else "tab:blue" for _, v in envs])
    ax.set_ylabel("clips predicted 'hurts voice' (%)")
    ax.set_title("Noise type, leave-one-environment-out (red = hurts voice in Stage 3)")
    ax.tick_params(axis="x", rotation=60)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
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
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import joblib
    motion, motion_model = evaluate_motion(args.data, args.seed)
    noise, noise_model = evaluate_noise(args.data, args.degradation, args.harm_snr, args.harm_eer, args.seed)

    args.models.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": motion_model, "features": MOTION_FEATURE_NAMES, "window": WINDOW, "rate": 50,
                 "classes": {0: "still", 1: "moving"}}, args.models / "context_motion.joblib")
    joblib.dump({"model": noise_model, "features": NOISE_FEATURE_NAMES, "rate": 16_000,
                 "classes": {0: "harmless for voice", 1: "hurts voice"}, "harmful_environments": noise["harmful_environments"]},
                args.models / "context_noise.joblib")

    args.results.mkdir(parents=True, exist_ok=True)
    summary = {"date": str(date.today()), "motion": motion, "noise": noise}
    (args.results / "context_results.json").write_text(json.dumps(summary, indent=2))
    rf, rb = motion["random_forest"], motion["rule_baseline"]
    ts, lo = noise["time_split"], noise["leave_one_environment_out"]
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
              f"Stage 3: {', '.join(noise['per_environment'][e]['description'] for e in noise['harmful_environments'])}.", "",
              "| Test | Accuracy | Balanced accuracy | Harmful recall | Harmless recall |", "|---|---|---|---|---|",
              f"| Time split (same environments, later recordings) | {ts['accuracy']:.2%} | {ts['balanced_accuracy']:.2%} | "
              f"{ts['recall_positive']:.2%} | {ts['recall_negative']:.2%} |",
              f"| Leave-one-environment-out (unseen environment) | {lo['accuracy']:.2%} | {lo['balanced_accuracy']:.2%} | "
              f"{lo['recall_positive']:.2%} | {lo['recall_negative']:.2%} |", "",
              "| Environment | Voice EER at SNR 0 dB | Harmful | Predicted harmful (unseen) |", "|---|---|---|---|"]
    for e, v in sorted(noise["per_environment"].items(), key=lambda kv: -(kv[1]["voice_eer"] or 0)):
        lines.append(f"| {v['description']} | {v['voice_eer']:.2%} | {'yes' if v['harmful'] else 'no'} | "
                     f"{v['predicted_harmful_share']:.0%} |")
    lines += ["", "Most useful features: motion " + ", ".join(f"`{n}`" for n, _ in motion["top_features"]) +
              "; noise " + ", ".join(f"`{n}`" for n, _ in noise["top_features"]) + "."]
    (args.results / "context_results.md").write_text("\n".join(lines) + "\n")
    print(f"  wrote {show(args.results / 'context_results.md')}, context_results.json and models in {show(args.models)}")
    plot_noise(args.results / "context_noise.png", noise)
    return 0


if __name__ == "__main__":
    sys.exit(main())
