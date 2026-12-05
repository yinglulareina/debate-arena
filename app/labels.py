"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Reading and writing span labels for the in-domain test set.

Each annotator has an own file, eval/labels_<name>.jsonl, so two people can
label the same sentences independently and their files never conflict. One
line holds the label of one sentence:

    {"id": "elon-musk-0007", "spans": [{"start": 42, "end": 54}], "annotator": "ying"}

An empty "spans" list means "everything in this sentence is supported".
"""

import json
import re
from pathlib import Path

WORD = re.compile(r"\S+")
# Punctuation that is not part of a word at its edges.
EDGE = ",;:.!?\"'“”‘’()"


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_labels(path):
    """Return {sentence id: list of spans} from one annotator's file."""
    return {record["id"]: record["spans"] for record in load_jsonl(path)}


def snap_to_words(sentence, start, end):
    """
    Widen a selection to whole words and drop punctuation at its edges.
    Returns (start, end), or None if the selection covers no word.
    """
    touched = [m for m in WORD.finditer(sentence) if m.start() < end and start < m.end()]
    if not touched:
        return None
    start, end = touched[0].start(), touched[-1].end()
    while start < end and sentence[start] in EDGE:
        start += 1
    while end > start and sentence[end - 1] in EDGE:
        end -= 1
    return (start, end) if start < end else None


def clean_spans(sentence, spans):
    """
    Make a list of selections valid: snap each one to whole words, sort
    them, and merge spans that overlap or touch.
    """
    snapped = []
    for span in spans:
        result = snap_to_words(sentence, int(span["start"]), int(span["end"]))
        if result:
            snapped.append(result)
    merged = []
    for start, end in sorted(snapped):
        # Spans separated only by whitespace are one span.
        if merged and not sentence[merged[-1][1]:start].strip():
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [{"start": start, "end": end} for start, end in merged]


def save_label(path, sentence_id, spans, annotator):
    """Add or replace one label and rewrite the annotator's file."""
    path = Path(path)
    records = {record["id"]: record for record in load_jsonl(path)}
    records[sentence_id] = {"id": sentence_id, "spans": spans, "annotator": annotator}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records.values():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)
