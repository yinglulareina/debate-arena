"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Make RAGTruth training data look more like app input (run 2, D29).

Run 1 was trained on one coherent passage per sentence and did poorly on
debate sentences, where the evidence is about five separate segments,
most of them unrelated, and sentences often start with a stance or
attribution phrase ("I think", "LeCun argues that"). Two changes, each
applied to a random part of the rows:

1. Segments (P_SEGMENTS of rows). The passage is cut into pieces of about
   100 words at sentence ends, the pieces are shuffled, and 1-2 pieces from
   other sources of the same task are inserted at random places. The
   inserted pieces are the ones with the most content words in common with
   the sentence, out of a random pool, so they are on a similar topic (in
   the app all segments come from the same speaker). No piece of the own
   passage is dropped, so everything that supported the sentence is still
   there and the labels stay correct.
2. Prefix (P_PREFIX of rows). A stance or attribution phrase is put in
   front of the sentence. Its words are labelled supported, following the
   boundary rule in docs/LABELING.md; the spans are shifted.

Other rows are left as they are, so the model still sees the original
format. The test split is copied unchanged: RAGTruth test numbers stay
comparable with run 1.

Usage:
    python scripts/augment_ragtruth.py            # data/ragtruth -> data/ragtruth_aug
"""

import argparse
import json
import random
import re
from pathlib import Path

SRC, DST = Path("data/ragtruth"), Path("data/ragtruth_aug")
SEED = 42
SEGMENT_WORDS = 100
P_SEGMENTS, P_PREFIX = 0.5, 0.3
POOL = 30                      # other sources looked at for distractors
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

STANCE = ["I think ", "I believe ", "In my view, ", "Honestly, ", "To be clear, ",
          "As I see it, ", "My point is that ", "The way I see it, "]
ATTRIBUTION = ["{} argues that ", "{} says that ", "{} believes that ", "According to {}, "]
NAMES = ["he", "she", "they", "the speaker", "the author", "Smith", "Chen", "Garcia"]
# First words that are lower-cased after a prefix ("I think the ...").
LOWER = {"the", "a", "an", "this", "that", "these", "those", "it", "its", "there",
         "in", "on", "at", "for", "however", "many", "some", "most", "both", "each",
         "while", "although", "after", "before", "during", "despite", "according",
         "additionally", "also", "overall", "they", "he", "she", "we", "one"}


def segments(text):
    """Cut text into pieces of about SEGMENT_WORDS words at sentence ends."""
    pieces, current = [], []
    for sentence in SENTENCE_END.split(text):
        current.append(sentence)
        if len(" ".join(current).split()) >= SEGMENT_WORDS:
            pieces.append(" ".join(current))
            current = []
    if current:
        pieces.append(" ".join(current))
    return pieces


def content_words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def add_segments(row, pieces, sources, rng):
    """Shuffle the own passage's pieces and insert 1-2 similar distractors."""
    own = list(pieces[row["source_id"]])
    rng.shuffle(own)
    words = content_words(row["sentence"])
    others = [s for s in sources[row["task"]] if s != row["source_id"]]
    pool = rng.sample(others, min(POOL, len(others)))
    # From each source in the pool: its first piece and one random piece.
    candidates = {p for s in pool for p in pieces[s][:1] + rng.sample(pieces[s], 1)}
    best = sorted(((len(words & content_words(p)), rng.random(), p) for p in candidates),
                  reverse=True)
    for _, _, piece in best[:rng.choice([1, 2])]:
        own.insert(rng.randrange(len(own) + 1), piece)
    return own


def add_prefix(row, rng):
    """Put a stance or attribution phrase in front; shift the spans."""
    if rng.random() < 0.5:
        prefix = rng.choice(STANCE)
    else:
        name = rng.choice(NAMES)
        prefix = rng.choice(ATTRIBUTION).format(name)
        prefix = prefix[0].upper() + prefix[1:]
    sentence = row["sentence"]
    first = sentence.split(maxsplit=1)[0] if sentence.split() else ""
    if first.lower().strip(",") in LOWER:
        sentence = sentence[0].lower() + sentence[1:]
    shift = len(prefix)
    spans = [{**s, "start": s["start"] + shift, "end": s["end"] + shift} for s in row["spans"]]
    return prefix + sentence, spans


def augment(rows, rng):
    pieces, sources = {}, {}
    for r in rows:
        if r["source_id"] not in pieces:
            pieces[r["source_id"]] = segments(r["evidence"][0])
            sources.setdefault(r["task"], []).append(r["source_id"])
    counts = {"segments": 0, "prefix": 0}
    for r in rows:
        r["augment"] = []
        if rng.random() < P_SEGMENTS:
            r["evidence"] = add_segments(r, pieces, sources, rng)
            r["augment"].append("segments")
        if rng.random() < P_PREFIX:
            r["sentence"], r["spans"] = add_prefix(r, rng)
            r["augment"].append("prefix")
        for k in r["augment"]:
            counts[k] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(SRC))
    parser.add_argument("--dst", default=str(DST))
    args = parser.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)

    for i, split in enumerate(["train", "val", "test"]):
        with open(src / f"{split}.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        if split == "test":
            counts = "copied unchanged"
        else:
            counts = augment(rows, random.Random(SEED + i))
        with open(dst / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} rows, {counts}")


if __name__ == "__main__":
    main()
