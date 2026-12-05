"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Compare the labels of two annotators and build the final test set.

    python scripts/label_agreement.py ying yongxuan
    python scripts/label_agreement.py ying yongxuan --merge

Without --merge the script prints the agreement (sentence level and word
level) and writes the sentences on which the two disagree to
eval/disagreements.txt, so they can be discussed.

With --merge it writes eval/indomain_labeled.jsonl: every sentence that both
annotators labeled, with the first annotator's spans. Run it after the
disagreements are resolved, that is, after the first annotator has corrected
their file with scripts/label.py.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT  # noqa: E402
from app.labels import load_jsonl, load_labels  # noqa: E402
from app.metrics import compare, word_labels  # noqa: E402


def marked(sentence, spans):
    """Sentence text with the labeled spans in [[double brackets]]."""
    text, at = "", 0
    for span in sorted(spans, key=lambda s: s["start"]):
        text += sentence[at:span["start"]] + "[[" + sentence[span["start"]:span["end"]] + "]]"
        at = span["end"]
    return text + sentence[at:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--merge", action="store_true",
                        help="write eval/indomain_labeled.jsonl from the first annotator")
    args = parser.parse_args()

    eval_dir = ROOT / "eval"
    samples = load_jsonl(eval_dir / "samples.jsonl")
    first = load_labels(eval_dir / f"labels_{args.first}.jsonl")
    second = load_labels(eval_dir / f"labels_{args.second}.jsonl")
    both = [s for s in samples if s["id"] in first and s["id"] in second]
    print(f"{args.first}: {len(first)} labeled, {args.second}: {len(second)} labeled, "
          f"both: {len(both)} of {len(samples)}")
    if not both:
        sys.exit("No sentence is labeled by both annotators yet.")

    result = compare(both, first, second)
    print(f"\nSentence level (is anything unsupported?)")
    print(f"  raw agreement  {result['sentence_agreement']:.3f}")
    print(f"  Cohen's kappa  {result['sentence_kappa']:.3f}")
    print(f"  unsupported according to {args.first}: "
          f"{result['unsupported_sentences']} of {result['sentences']}")
    print(f"Word level (which words?), {args.first} as reference")
    print(f"  F1 {result['word']['f1']:.3f}  "
          f"(precision {result['word']['precision']:.3f}, recall {result['word']['recall']:.3f})")

    different = [s for s in both
                 if word_labels(s["sentence"], first[s["id"]])
                 != word_labels(s["sentence"], second[s["id"]])]
    out = eval_dir / "disagreements.txt"
    with open(out, "w", encoding="utf-8") as f:
        for s in different:
            f.write(f"{s['id']}  ({s['mode']})\n")
            f.write(f"  {args.first:10s} {marked(s['sentence'], first[s['id']])}\n")
            f.write(f"  {args.second:10s} {marked(s['sentence'], second[s['id']])}\n\n")
    print(f"\n{len(different)} sentences are labeled differently; see {out}")

    if args.merge:
        merged = eval_dir / "indomain_labeled.jsonl"
        with open(merged, "w", encoding="utf-8") as f:
            for s in both:
                record = {**s, "spans": first[s["id"]],
                          "annotator": f"{args.first}+{args.second}"}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(both)} sentences to {merged}")


if __name__ == "__main__":
    main()
