"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Fine-tune ModernBERT-base for token classification on RAGTruth.

Input is built by detector/align.py ([CLS] sentence [SEP] evidence [SEP]);
only sentence tokens are trained. The best epoch by validation token F1 is
saved to --output/best.

Usage (Colab, T4):
    python scripts/train_detector.py --output /content/drive/MyDrive/detector-run1
Run 2 (augmented data, D29):
    python scripts/train_detector.py --data data/ragtruth_aug --output .../detector-run2
After a Colab disconnect, run the same command with --resume.
Quick local check:
    python scripts/train_detector.py --output /tmp/run --limit 32 --max-steps 2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer,
                          TrainingArguments)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detector.align import IGNORE, encode  # noqa: E402

BASE_MODEL = "answerdotai/ModernBERT-base"
DATA_DIR = Path("data/ragtruth")
LABELS = {0: "supported", 1: "unsupported"}


def load_split(tokenizer, data_dir, name, max_length, limit=None):
    """Encode one split. Pairs longer than max_length are skipped."""
    rows = []
    with open(Path(data_dir) / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            enc = encode(tokenizer, r["sentence"], r["evidence"], r["spans"], max_length)
            if enc is None:
                continue
            rows.append({"input_ids": enc["input_ids"],
                         "attention_mask": enc["attention_mask"],
                         "labels": enc["labels"],
                         "length": len(enc["input_ids"])})
            if limit and len(rows) >= limit:
                break
    print(f"{name}: {len(rows)} examples")
    return Dataset.from_list(rows)


def positive_prob(logits, labels):
    # Keep only P(unsupported) so evaluation does not hold all logits.
    return torch.softmax(logits.float(), dim=-1)[..., 1]


def compute_metrics(eval_pred):
    """Token F1 and sentence F1 for the unsupported class at threshold 0.5."""
    probs, labels = eval_pred.predictions, eval_pred.label_ids
    mask = labels != IGNORE
    pred = probs > 0.5

    gold_tok, pred_tok = labels[mask] == 1, pred[mask]
    # A sentence is unsupported if any of its tokens is.
    gold_sent = ((labels == 1) & mask).any(axis=1)
    pred_sent = (pred & mask).any(axis=1)

    def f1(gold, guess):
        tp = np.sum(gold & guess)
        p = tp / max(np.sum(guess), 1)
        r = tp / max(np.sum(gold), 1)
        return p, r, 2 * p * r / max(p + r, 1e-9)

    tp, tr, tf = f1(gold_tok, pred_tok)
    sp, sr, sf = f1(gold_sent, pred_sent)
    return {"token_precision": tp, "token_recall": tr, "token_f1": tf,
            "sentence_precision": sp, "sentence_recall": sr, "sentence_f1": sf}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="run folder (use Google Drive on Colab)")
    parser.add_argument("--data", default=str(DATA_DIR),
                        help="folder with train/val.jsonl (data/ragtruth_aug for run 2)")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None, help="use only N examples per split")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last checkpoint in --output")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train = load_split(tokenizer, args.data, "train", args.max_length, args.limit)
    val = load_split(tokenizer, args.data, "val", args.max_length, args.limit)

    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL, num_labels=2, id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()})

    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=0.1,
        weight_decay=0.01,
        # T4 has no bf16; fp16 halves memory and is about 2x faster.
        fp16=torch.cuda.is_available(),
        # Inputs range from about 100 to 1024 tokens: batching similar
        # lengths together removes most of the padding.
        train_sampling_strategy="group_by_length",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="token_f1",
        logging_steps=50,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=val,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
        preprocess_logits_for_metrics=positive_prob,
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2))
    best = Path(args.output) / "best"
    trainer.save_model(best)
    with open(best / "val_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved best model to {best}")


if __name__ == "__main__":
    main()
