"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Pick the decision threshold on the validation set and store it with the model.

Reads the token probabilities that eval_ragtruth.py saved
(preds_val.jsonl, preds_test.jsonl), so the model does not run again.
The threshold with the best validation F1 is chosen, then reported once on
test. It is written to config.json as "detector_threshold", so
detector.py uses it by default and the app never needs to know its value
(docs/INTERFACE.md, section 2).

Usage:
    python scripts/tune_threshold.py --model weights/detector-run1
    python scripts/tune_threshold.py --model weights/detector-run1 --metric token --save
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ragtruth import score  # noqa: E402

GRID = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 ... 0.95


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--metric", default="sentence", choices=["sentence", "token"],
                        help="F1 to maximise on val (default: sentence, the unit the UI shows)")
    parser.add_argument("--save", action="store_true", help="write the threshold to config.json")
    args = parser.parse_args()

    model = Path(args.model)
    val = load(model / "preds_val.jsonl")
    test = load(model / "preds_test.jsonl")

    print(f"{'thr':>5} | {'token P':>7} {'R':>5} {'F1':>5} | {'sent P':>6} {'R':>5} {'F1':>5}")
    rows = []
    for t in GRID:
        r = score(val, t)
        rows.append(r)
        tok, sen = r["token"], r["sentence"]
        print(f"{t:>5.2f} | {tok['precision']:>7.3f} {tok['recall']:>5.3f} {tok['f1']:>5.3f} | "
              f"{sen['precision']:>6.3f} {sen['recall']:>5.3f} {sen['f1']:>5.3f}")

    best = max(rows, key=lambda r: r[args.metric]["f1"])
    threshold = best["threshold"]
    print(f"\nBest on val by {args.metric} F1: threshold {threshold}")

    result = {"threshold": threshold, "chosen_by": f"val {args.metric} F1",
              "val": score(val, threshold), "test": score(test, threshold),
              "test_at_0.5": score(test, 0.5)}
    for name in ["test_at_0.5", "test"]:
        r = result[name]
        print(f"{name:>12}: token F1 {r['token']['f1']:.3f} (P {r['token']['precision']:.3f}, "
              f"R {r['token']['recall']:.3f}) | sentence F1 {r['sentence']['f1']:.3f} "
              f"(P {r['sentence']['precision']:.3f}, R {r['sentence']['recall']:.3f})")

    with open(model / "threshold.json", "w") as f:
        json.dump(result, f, indent=2)

    if args.save:
        config_path = model / "config.json"
        config = json.loads(config_path.read_text())
        config["detector_threshold"] = threshold
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"Saved detector_threshold={threshold} to {config_path}")


if __name__ == "__main__":
    main()
