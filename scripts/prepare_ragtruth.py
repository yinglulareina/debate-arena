"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Turn RAGTruth into sentence-level records for training the detector.

Each response is split into sentences, because the detector checks one
sentence at a time. Every sentence keeps the full source as its evidence.
All four RAGTruth hallucination types become label 1 (docs/LABELING.md,
section 2). Output uses the same fields as eval/indomain_labeled.jsonl.

Usage:
    python scripts/prepare_ragtruth.py
Reads  data/ragtruth/raw/response.jsonl and source_info.jsonl
Writes data/ragtruth/{train,val,test}.jsonl
"""

import json
import random
import re
from pathlib import Path

RAW_DIR = Path("data/ragtruth/raw")
OUT_DIR = Path("data/ragtruth")

# Data2txt (structured restaurant data) is far from spoken evidence: not used.
TASKS = {"QA", "Summary"}
VAL_FRACTION = 0.1
SEED = 42
MIN_WORDS = 3

# A sentence ends at . ! or ? followed by whitespace or the end of the text.
SENTENCE_RE = re.compile(r"\S.*?(?:[.!?]+(?=\s|$)|$)", re.S)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def evidence_text(source):
    info = source["source_info"]
    if source["task_type"] == "QA":
        return info["question"] + "\n" + info["passages"]
    return info  # Summary: the news article


def split_sentences(text):
    """Return (start, end) character ranges of the sentences in text."""
    ranges = []
    for match in SENTENCE_RE.finditer(text):
        start, end = match.start(), match.end()
        while end > start and text[end - 1].isspace():
            end -= 1
        ranges.append((start, end))
    return ranges


def spans_in_sentence(labels, start, end):
    """Clip response-level label spans to one sentence, sentence offsets."""
    spans = []
    for label in labels:
        a, b = max(label["start"], start), min(label["end"], end)
        if a < b:
            spans.append({"start": a - start, "end": b - start})
    return sorted(spans, key=lambda s: s["start"])


def build_records(responses, sources):
    records = []
    for response in responses:
        # Skip incorrect refusals and truncated answers: not real claims.
        if response["quality"] != "good":
            continue
        source = sources[response["source_id"]]
        if source["task_type"] not in TASKS:
            continue
        text = response["response"]
        for i, (start, end) in enumerate(split_sentences(text)):
            sentence = text[start:end]
            if len(sentence.split()) < MIN_WORDS:
                continue
            records.append({
                "id": f"rt-{response['id']}-{i}",
                "source_id": response["source_id"],
                "task": source["task_type"],
                "split": response["split"],
                "sentence": sentence,
                "evidence": [evidence_text(source)],
                "spans": spans_in_sentence(response["labels"], start, end),
            })
    return records


def main():
    responses = load_jsonl(RAW_DIR / "response.jsonl")
    sources = {s["source_id"]: s for s in load_jsonl(RAW_DIR / "source_info.jsonl")}

    # Check that the label offsets point at the labelled text.
    for r in responses:
        for label in r["labels"]:
            assert r["response"][label["start"]:label["end"]] == label["text"], r["id"]

    records = build_records(responses, sources)

    # Validation is taken from the RAGTruth train split by source_id, so the
    # same article never appears in both train and val.
    train_sources = sorted({r["source_id"] for r in records if r["split"] == "train"})
    random.Random(SEED).shuffle(train_sources)
    val_sources = set(train_sources[:int(len(train_sources) * VAL_FRACTION)])

    splits = {"train": [], "val": [], "test": []}
    for r in records:
        if r["split"] == "test":
            splits["test"].append(r)
        elif r["source_id"] in val_sources:
            splits["val"].append(r)
        else:
            splits["train"].append(r)

    for name, rows in splits.items():
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        positive = sum(bool(r["spans"]) for r in rows)
        print(f"{name}: {len(rows)} sentences, {positive} with spans "
              f"({positive / len(rows):.1%})")


if __name__ == "__main__":
    main()