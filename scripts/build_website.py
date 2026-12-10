"""
Build the project website from the latest results.

Reads the result files of Stages 2-6 (results/*.json), keeps the numbers the page shows, and
bakes them into website/template.html, so the page needs no server and no internet connection
(except Google Fonts). Rerun it whenever results change.

Run from the project root:
    python scripts/build_website.py

Outputs:
    results/site_data.json  the same numbers for the Vue website, served by the Go server (server/)
    website/index.html      complete page: open it in a browser, or serve it with GitHub Pages
    website/artifact.html   the same page without <html>/<head>/<body>, for publishing as an Artifact
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPLIT = "<!--BODY-->"
NEEDED = ["trust_model", "selector_results", "degradation_face", "degradation_voice", "context_results",
          "keystroke_results", "keystroke_enrolment", "face_results", "voice_results"]


def load(results: Path, name: str):
    path = results / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"missing {path}: run the stage that writes it first")
    return json.loads(path.read_text())


def collect(results: Path) -> dict:
    r = {name: load(results, name) for name in NEEDED}
    trust = r["trust_model"]
    trust["voice_model_comparison"] = {k: {"mae": v["mae"], "mae_loud": v["mae_loud"]}
                                       for k, v in trust["voice_model_comparison"].items()}
    enrol = r["keystroke_enrolment"]["results"]
    ctx = r["context_results"]
    sel = r["selector_results"]
    return {
        "built": str(date.today()),
        "trust": trust,
        "stage2": {
            "keystroke": {"baseline": r["keystroke_results"]["baseline"]["eer"],
                          "model": r["keystroke_results"]["typenet"]["eer"],
                          "participants": r["keystroke_results"]["test_participants"],
                          "pairs": r["keystroke_results"]["test_pairs"],
                          "enrol": {g: v["eer"] for g, v in enrol["TypeNet-style LSTM (trained)"].items()},
                          "enrol_baseline": {g: v["eer"] for g, v in enrol["Baseline (no training)"].items()}},
            "face": {"baseline": r["face_results"]["baseline"]["eer"], "model": r["face_results"]["facenet"]["eer"],
                     "accuracy": r["face_results"]["facenet"]["lfw_accuracy"], "pairs": r["face_results"]["pairs"]},
            "voice": {"baseline": r["voice_results"]["baseline"]["eer"], "model": r["voice_results"]["wespeaker"]["eer"],
                      "ecapa": r["voice_results"]["ecapa"]["eer"], "pairs": r["voice_results"]["pairs"],
                      "speakers": len(r["voice_results"]["test_speakers"])},
        },
        "face_degradation": r["degradation_face"]["conditions"],
        "voice_degradation": [{"env": v["environment"], "db": v["ambient_db"], "eer": v["eer"]}
                              for v in r["degradation_voice"]["results"]],
        "context": {
            "motion": {k: ctx["motion"][k] for k in ("windows", "users", "activity_accuracy")}
                      | {"forest": ctx["motion"]["random_forest"]["accuracy"],
                         "rule": ctx["motion"]["rule_baseline"]["accuracy"]},
            "noise": {v: {"unseen": d["leave_one_environment_out"]["balanced_accuracy"],
                          "same": d["time_split"]["balanced_accuracy"]}
                      for v, d in ctx["noise"]["variants"].items()},
            "harmful": ctx["noise"]["harmful_environments"],
        },
        "selector": {"sessions": sel["sessions"], "triggers": sel["triggers"], "strategies": sel["strategies"],
                     "summary": sel["summary"], "scenarios": sel["scenarios"]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--website", type=Path, default=ROOT / "website")
    args = parser.parse_args()

    template = (args.website / "template.html").read_text(encoding="utf-8")
    if SPLIT not in template or "__DATA__" not in template:
        raise SystemExit("template.html needs a <!--BODY--> marker and a __DATA__ placeholder")
    site = collect(args.results)
    (args.results / "site_data.json").write_text(json.dumps(site, separators=(",", ":")))   # for the Go server
    data = json.dumps(site, separators=(",", ":")).replace("</", "<\\/")
    page = template.replace("__DATA__", data)
    head, body = page.split(SPLIT, 1)
    (args.website / "artifact.html").write_text(head + body, encoding="utf-8")
    full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            f"{head}</head>\n<body>\n{body}</body>\n</html>\n")
    (args.website / "index.html").write_text(full, encoding="utf-8")
    print(f"wrote {args.website / 'index.html'} and {args.website / 'artifact.html'} "
          f"({len(full) / 1024:.0f} KB, data {len(data) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
