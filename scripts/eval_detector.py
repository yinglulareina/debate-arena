"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Evaluate a detector on the labeled in-domain test set.

    python scripts/eval_detector.py detector.detector_nli
    python scripts/eval_detector.py detector.detector --model <path> --device mps
    python scripts/eval_detector.py detector.detector_nli --labels eval/labels_ying.jsonl

The detector is any module with a Detector class that follows
docs/INTERFACE.md. For every labeled sentence the script calls detect() with
the same evidence the app would send, and compares the result with the
human labels. It prints precision, recall and F1 at sentence level and word
level, for all sentences and for each generation mode, the scores for a
range of thresholds, and the time per sentence.

By default the labels come from eval/indomain_labeled.jsonl. With --labels,
one annotator's file is used instead, which is useful before the final set
exists.
"""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT  # noqa: E402
from app.labels import load_jsonl, load_labels  # noqa: E402
from app.metrics import compare  # noqa: E402

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def predict(detector, records, threshold):
    """Run the detector on every record. Returns ({id: spans}, ms per call)."""
    spans, times = {}, []
    for record in records:
        begin = time.perf_counter()
        result = detector.detect(record["sentence"], record["evidence"], threshold=threshold)
        times.append((time.perf_counter() - begin) * 1000)
        spans[record["id"]] = result["spans"]
    return spans, times


def show(name, result):
    s, w = result["sentence"], result["word"]
    print(f"  {name:14s} n={result['sentences']:3d} (unsupported {result['unsupported_sentences']:3d})  "
          f"sentence P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['f1']:.3f}   "
          f"word P {w['precision']:.3f} R {w['recall']:.3f} F1 {w['f1']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("module", help="for example detector.detector_nli")
    parser.add_argument("--model", default=None, help="model path or hub id")
    parser.add_argument("--device", default="cpu", help="cuda, mps or cpu")
    parser.add_argument("--labels", default=None,
                        help="one annotator's label file instead of the final set")
    parser.add_argument("--threshold", type=float, default=None,
                        help="threshold for the main result (default: the detector's own)")
    parser.add_argument("--out", default=None, help="also save the numbers as JSON")
    args = parser.parse_args()

    eval_dir = ROOT / "eval"
    if args.labels:
        gold = load_labels(args.labels)
        records = [s for s in load_jsonl(eval_dir / "samples.jsonl") if s["id"] in gold]
    else:
        records = load_jsonl(eval_dir / "indomain_labeled.jsonl")
        gold = {record["id"]: record["spans"] for record in records}
    if not records:
        sys.exit("No labeled sentences found. Label with scripts/label.py first.")

    detector = importlib.import_module(args.module).Detector(
        model_path=args.model, device=args.device)
    detector.detect(records[0]["sentence"], records[0]["evidence"])   # warm-up

    predicted, times = predict(detector, records, args.threshold)
    print(f"{args.module} on {len(records)} sentences")
    show("all", compare(records, gold, predicted))
    for mode in sorted({r["mode"] for r in records}):
        show(mode, compare([r for r in records if r["mode"] == mode], gold, predicted))
    times.sort()
    print(f"  time per sentence: mean {sum(times) / len(times):.0f} ms, "
          f"median {times[len(times) // 2]:.0f} ms, max {times[-1]:.0f} ms ({args.device})")

    print("\nBy threshold (sentence F1 / word F1)")
    sweep = {}
    for threshold in THRESHOLDS:
        result = compare(records, gold, predict(detector, records, threshold)[0])
        sweep[threshold] = result
        print(f"  {threshold:.1f}   {result['sentence']['f1']:.3f} / {result['word']['f1']:.3f}")

    if args.out:
        summary = {"module": args.module, "model": args.model, "device": args.device,
                   "sentences": len(records), "main": compare(records, gold, predicted),
                   "mean_ms": round(sum(times) / len(times), 1),
                   "by_threshold": {str(t): r for t, r in sweep.items()}}
        Path(args.out).write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
