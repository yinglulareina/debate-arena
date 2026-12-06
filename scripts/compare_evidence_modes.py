"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Compare two ways of giving the evidence to the detector, on RAGTruth val
made to look like app input (D28):

    joined   - all segments in one input
    separate - one input per segment; a word is supported if any segment
               supports it

RAGTruth gives one long passage per sentence; the app gives about five
segments of about 100 words, the most relevant first. To imitate this, each
passage is cut into segments of about 100 words, the 3 segments with the
most words in common with the sentence are kept (a stand-in for retrieval),
and 2 segments from other sources are added at the end as distractors.
Both modes get exactly the same segments and the same threshold.

Only RAGTruth val is used, so the choice does not depend on the labelled
in-domain test set.

Usage:
    python scripts/compare_evidence_modes.py --model weights/detector-run1 --device mps
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.metrics import compare  # noqa: E402
from detector.detector import DEFAULT_MODEL, Detector  # noqa: E402
from augment_ragtruth import content_words, segments  # noqa: E402

RELEVANT, DISTRACTORS = 3, 2


def build_inputs(rows, seed):
    """Give every row app-like evidence: 3 relevant + 2 distractor segments."""
    rng = random.Random(seed)
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source_id"], segments(r["evidence"][0]))
    sources = list(by_source)
    for r in rows:
        words = content_words(r["sentence"])
        own = sorted(by_source[r["source_id"]],
                     key=lambda s: -len(words & content_words(s)))[:RELEVANT]
        others = rng.sample([s for s in sources if s != r["source_id"]], DISTRACTORS)
        r["app_evidence"] = own + [rng.choice(by_source[s]) for s in others]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open("data/ragtruth/val.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:args.limit]
    rows = build_inputs(rows, args.seed)
    gold = {r["id"]: r["spans"] for r in rows}
    print(f"{len(rows)} val sentences, {sum(bool(s) for s in gold.values())} with spans")

    results = {}
    for mode in ["joined", "separate"]:
        detector = Detector(args.model, device=args.device, evidence_mode=mode)
        predicted = {}
        for i, r in enumerate(rows):
            predicted[r["id"]] = detector.detect(r["sentence"], r["app_evidence"])["spans"]
            if i % 1000 == 0:
                print(f"  {mode}: {i}/{len(rows)}")
        result = compare(rows, gold, predicted)
        results[mode] = result
        s, w = result["sentence"], result["word"]
        print(f"{mode:9s} threshold {detector.threshold}: sentence P {s['precision']:.3f} "
              f"R {s['recall']:.3f} F1 {s['f1']:.3f} | word P {w['precision']:.3f} "
              f"R {w['recall']:.3f} F1 {w['f1']:.3f}")

    out = Path(args.model or DEFAULT_MODEL) / "evidence_modes_val.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
