"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Tests for the NLI baseline detector, the label files and the metrics.
The NLI model is replaced by a small scoring function, so nothing is
downloaded.
"""

import pytest

from app.labels import clean_spans, load_labels, save_label, snap_to_words
from app.metrics import cohen_kappa, compare, precision_recall_f1, word_labels
from detector.detector_nli import Detector, split_clauses
from tests.test_contract import EVIDENCE, SENTENCES, check_result

SENTENCE = "LeCun argues that LLMs lack a world model, and they will reach AGI by 2030."


def fake_scorer(pairs):
    """
    Entailment probability = share of the hypothesis words that occur in the
    premise. Enough to test the logic around the model.
    """
    scores = []
    for premise, hypothesis in pairs:
        known = set(premise.lower().replace(",", " ").split())
        words = hypothesis.lower().replace(",", " ").replace(".", " ").split()
        scores.append(sum(word in known for word in words) / max(1, len(words)))
    return scores


@pytest.fixture()
def detector():
    return Detector(scorer=fake_scorer)


def test_split_clauses():
    clauses = [SENTENCE[a:b] for a, b in split_clauses(SENTENCE)]
    assert clauses == ["LeCun argues that LLMs lack a world model",
                       "and they will reach AGI by 2030"]
    # Short pieces are joined to a neighbour instead of standing alone.
    text = "Yes, I think so, but the limiting factor is chips because demand is growing fast."
    assert [text[a:b] for a, b in split_clauses(text)] == [
        "Yes, I think so", "but the limiting factor is chips",
        "because demand is growing fast"]
    assert split_clauses("One clause only.") == [(0, 15)]


def test_nli_detector_flags_the_unsupported_clause(detector):
    evidence = ["LeCun argues that LLMs lack a world model",
                "they cannot plan and they do not understand the physical world"]
    result = detector.detect(SENTENCE, evidence, threshold=0.4)
    check_result(SENTENCE, result)
    assert result["supported"] is False
    assert [SENTENCE[s["start"]:s["end"]] for s in result["spans"]] == [
        "and they will reach AGI by 2030"]
    # A sentence that one segment fully covers is supported.
    fine = detector.detect("LLMs lack a world model.", evidence, threshold=0.4)
    assert fine == {"supported": True, "sentence_score": 0.0, "spans": []}


@pytest.mark.parametrize("sentence", SENTENCES)
def test_nli_detector_follows_the_contract(detector, sentence):
    flagged = []
    for threshold in (0.1, 0.5, 0.9):
        result = detector.detect(sentence, EVIDENCE, threshold=threshold)
        check_result(sentence, result)
        assert all(span["score"] >= threshold for span in result["spans"])
        flagged.append(sum(s["end"] - s["start"] for s in result["spans"]))
    assert flagged[0] >= flagged[1] >= flagged[2]
    assert detector.detect(sentence, EVIDENCE) == detector.detect(sentence, EVIDENCE)


def test_nli_detector_corner_cases(detector):
    assert detector.detect("  ", EVIDENCE) == {"supported": True, "sentence_score": 0.0, "spans": []}
    result = detector.detect(SENTENCES[0], [])
    assert result["supported"] is False and result["spans"][0]["score"] == 1.0
    assert SENTENCES[0][result["spans"][0]["start"]:result["spans"][0]["end"]] == SENTENCES[0]


def test_snap_and_clean_spans():
    text = "It will reach AGI by 2030, I think."
    # Half-selected words are widened; edge punctuation is dropped.
    assert snap_to_words(text, 9, 23) == (8, 25)          # "reach AGI by 2030"
    assert text[8:25] == "reach AGI by 2030"
    assert snap_to_words(text, 26, 27) is None            # only a space
    assert snap_to_words(text, 25, 26) == (21, 25)        # a comma selects its word
    # Overlapping and touching selections become one span, in order.
    spans = clean_spans(text, [{"start": 17, "end": 24}, {"start": 8, "end": 15},
                               {"start": 14, "end": 19}, {"start": 29, "end": 33}])
    assert [text[s["start"]:s["end"]] for s in spans] == ["reach AGI by 2030", "think"]


def test_label_file_roundtrip(tmp_path):
    path = tmp_path / "labels_test.jsonl"
    assert load_labels(path) == {}
    assert save_label(path, "a-0001", [{"start": 0, "end": 4}], "test") == 1
    assert save_label(path, "a-0002", [], "test") == 2
    assert save_label(path, "a-0001", [], "test") == 2      # replaced, not added
    assert load_labels(path) == {"a-0001": [], "a-0002": []}


def test_metrics():
    text = "It will reach AGI by 2030."
    assert word_labels(text, [{"start": 8, "end": 25}]) == [0, 0, 1, 1, 1, 1]
    assert word_labels(text, []) == [0, 0, 0, 0, 0, 0]

    scores = precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
    assert (scores["precision"], scores["recall"], scores["f1"]) == (0.5, 0.5, 0.5)
    assert precision_recall_f1([0, 0], [0, 0])["f1"] == 0.0

    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == 0.0
    assert cohen_kappa([0, 0, 0], [0, 0, 0]) == 1.0

    records = [{"id": "a", "sentence": text}, {"id": "b", "sentence": "All fine here."},
               {"id": "c", "sentence": "Not labeled by both."}]
    gold = {"a": [{"start": 14, "end": 25}], "b": [], "c": []}
    predicted = {"a": [{"start": 8, "end": 25}], "b": [{"start": 0, "end": 3}]}
    result = compare(records, gold, predicted)
    assert result["sentences"] == 2 and result["unsupported_sentences"] == 1
    # Sentence level: both flagged, one of them wrongly.
    assert (result["sentence"]["precision"], result["sentence"]["recall"]) == (0.5, 1.0)
    # Word level: 3 gold words, 5 predicted words, 3 in common.
    assert (result["word"]["tp"], result["word"]["fp"], result["word"]["fn"]) == (3, 2, 0)
