"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Metrics for the hallucination detector and for annotator agreement.

Two levels are measured, because they answer different questions:
  sentence level - is there anything unsupported in this sentence?
  word level     - which words are unsupported?
The positive class is "unsupported" at both levels. Spans are lists of
{"start", "end"} character offsets into the sentence.
"""

import re

WORD = re.compile(r"\S+")


def word_labels(sentence, spans):
    """One 0/1 label per word: 1 if the word overlaps any span."""
    labels = []
    for match in WORD.finditer(sentence):
        overlaps = any(span["start"] < match.end() and match.start() < span["end"]
                       for span in spans)
        labels.append(1 if overlaps else 0)
    return labels


def precision_recall_f1(gold, predicted):
    """
    Precision, recall and F1 of the positive class for two 0/1 lists.
    A value is 0.0 when its denominator is zero.
    """
    tp = sum(1 for g, p in zip(gold, predicted) if g == 1 and p == 1)
    fp = sum(1 for g, p in zip(gold, predicted) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(gold, predicted) if g == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def cohen_kappa(a, b):
    """
    Cohen's kappa for two 0/1 lists: agreement corrected for the agreement
    expected by chance. 1 is perfect agreement, 0 is chance level.
    """
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    rate_a, rate_b = sum(a) / n, sum(b) / n
    expected = rate_a * rate_b + (1 - rate_a) * (1 - rate_b)
    if expected == 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 3)


def compare(records, gold_spans, predicted_spans):
    """
    Compare two span annotations of the same sentences.

    records: list of dicts with "id" and "sentence".
    gold_spans, predicted_spans: dicts from id to a list of spans.
    Only ids present in both dicts are used. Returns sentence-level and
    word-level scores and the number of sentences compared.
    """
    gold_sentences, predicted_sentences = [], []
    gold_words, predicted_words = [], []
    for record in records:
        key = record["id"]
        if key not in gold_spans or key not in predicted_spans:
            continue
        gold = word_labels(record["sentence"], gold_spans[key])
        predicted = word_labels(record["sentence"], predicted_spans[key])
        gold_words.extend(gold)
        predicted_words.extend(predicted)
        gold_sentences.append(1 if any(gold) else 0)
        predicted_sentences.append(1 if any(predicted) else 0)
    return {
        "sentences": len(gold_sentences),
        "unsupported_sentences": sum(gold_sentences),
        "sentence": precision_recall_f1(gold_sentences, predicted_sentences),
        "word": precision_recall_f1(gold_words, predicted_words),
        "sentence_kappa": cohen_kappa(gold_sentences, predicted_sentences),
        "sentence_agreement": round(
            sum(1 for g, p in zip(gold_sentences, predicted_sentences) if g == p)
            / len(gold_sentences), 3) if gold_sentences else 0.0,
    }
