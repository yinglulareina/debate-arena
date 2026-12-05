"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Build model input and token labels for one (sentence, evidence) pair.
Used by training and by detector.py, so both follow the same rules
(docs/INTERFACE.md, section 4).

Input:  [CLS] sentence [SEP] evidence [SEP]
Labels: sentence tokens get the label of their word (0 or 1); special
        tokens and evidence tokens get -100 and are ignored by the loss.
"""

import re

IGNORE = -100
WORD_RE = re.compile(r"\S+")


def char_labels(sentence, spans):
    """Label per character: word label for word chars, None for spaces.

    A word is 1 if any annotated span overlaps it, so labels always cover
    whole words even if the annotation cut a word in half.
    """
    labels = [None] * len(sentence)
    for word in WORD_RE.finditer(sentence):
        start, end = word.span()
        bad = any(s["start"] < end and s["end"] > start for s in spans)
        for i in range(start, end):
            labels[i] = int(bad)
    return labels


def encode(tokenizer, sentence, evidence, spans=None, max_length=1024):
    """Tokenize one pair. With spans, also return token labels.

    Returns the tokenizer output (with offset_mapping) plus "labels" when
    spans is given. Returns None if the pair does not fit in max_length.
    """
    enc = tokenizer(sentence, "\n\n".join(evidence),
                    return_offsets_mapping=True, truncation=False)
    if len(enc["input_ids"]) > max_length:
        return None
    if spans is None:
        return enc

    chars = char_labels(sentence, spans)
    labels = []
    for seq_id, (a, b) in zip(enc.sequence_ids(), enc["offset_mapping"]):
        # Only sentence tokens are trained. ModernBERT offsets include the
        # space before a word, so spaces (None) are skipped.
        values = [chars[i] for i in range(a, b) if chars[i] is not None] if seq_id == 0 else []
        labels.append(max(values) if values else IGNORE)
    enc["labels"] = labels
    return enc
