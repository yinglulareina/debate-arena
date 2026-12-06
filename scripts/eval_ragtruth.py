"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Evaluate a trained detector on a RAGTruth split (train, val or test).
For the labeled in-domain set, use scripts/eval_detector.py.

Reports token-level and sentence-level precision, recall and F1 for the
unsupported class. A sentence counts as unsupported if any of its tokens is
above the threshold (same rule as detector.py). Also writes the token
probabilities to preds_<split>.jsonl in the model folder, so the threshold
can be tuned later without running the model again.

Usage:
    python scripts/eval_ragtruth.py --model /content/drive/MyDrive/detector-run1/best --split test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detector.align import IGNORE, encode  # noqa: E402

DATA_DIR = Path("data/ragtruth")


def prf(gold, guess):
    tp = int(np.sum(gold & guess))
    p = tp / max(int(np.sum(guess)), 1)
    r = tp / max(int(np.sum(gold)), 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}


def score(preds, threshold):
    """Token and sentence metrics from saved predictions."""
    tok_gold, tok_pred, sent_gold, sent_pred = [], [], [], []
    for p in preds:
        labels = np.array(p["labels"]) == 1
        guess = np.array(p["probs"]) > threshold
        tok_gold.append(labels)
        tok_pred.append(guess)
        sent_gold.append(labels.any())
        sent_pred.append(guess.any())
    return {"threshold": threshold,
            "token": prf(np.concatenate(tok_gold), np.concatenate(tok_pred)),
            "sentence": prf(np.array(sent_gold), np.array(sent_pred))}


@torch.no_grad()
def predict(model, tokenizer, rows, device, max_length, batch_size):
    """Return one record per sentence: P(unsupported) and gold label per token."""
    encoded = []
    for r in rows:
        enc = encode(tokenizer, r["sentence"], r["evidence"], r["spans"], max_length)
        if enc is not None:
            encoded.append((r["id"], enc))
    # Sort by length so each batch has little padding.
    encoded.sort(key=lambda x: len(x[1]["input_ids"]))

    preds = []
    for i in range(0, len(encoded), batch_size):
        batch = encoded[i:i + batch_size]
        width = max(len(e["input_ids"]) for _, e in batch)
        ids = torch.full((len(batch), width), tokenizer.pad_token_id)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for j, (_, e) in enumerate(batch):
            n = len(e["input_ids"])
            ids[j, :n] = torch.tensor(e["input_ids"])
            mask[j, :n] = 1
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        probs = torch.softmax(logits.float(), dim=-1)[..., 1].cpu().numpy()
        for j, (rid, e) in enumerate(batch):
            keep = [k for k, lab in enumerate(e["labels"]) if lab != IGNORE]
            preds.append({"id": rid,
                          "probs": [round(float(probs[j, k]), 4) for k in keep],
                          "labels": [e["labels"][k] for k in keep]})
        if (i // batch_size) % 50 == 0:
            print(f"{i + len(batch)}/{len(encoded)}")
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--data", default=str(DATA_DIR),
                        help="folder with the splits (data/ragtruth_aug for run 2)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(device).eval()
    if device == "cuda":
        model.half()

    with open(Path(args.data) / f"{args.split}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][:args.limit]

    preds = predict(model, tokenizer, rows, device, args.max_length, args.batch_size)
    out = Path(args.model) / f"preds_{args.split}.jsonl"
    with open(out, "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")

    result = score(preds, args.threshold)
    result.update({"split": args.split, "sentences": len(preds),
                   "skipped_too_long": len(rows) - len(preds)})
    print(json.dumps(result, indent=2))
    with open(Path(args.model) / f"metrics_{args.split}.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
