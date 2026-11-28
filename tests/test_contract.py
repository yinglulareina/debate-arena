"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Contract tests for the detector interface described in docs/INTERFACE.md.

By default the tests run against the stub. To test the real model:

    DETECTOR_MODULE=detector.detector DETECTOR_MODEL=<path-or-hub-id> \
    DETECTOR_DEVICE=cuda pytest tests/test_contract.py

Set DETECTOR_MAX_MS (for example 200) to also check the speed limit.
"""

import importlib
import os
import time

import pytest

MODULE = os.environ.get("DETECTOR_MODULE", "detector.detector_stub")
MODEL = os.environ.get("DETECTOR_MODEL")
DEVICE = os.environ.get("DETECTOR_DEVICE", "cpu")
MAX_MS = os.environ.get("DETECTOR_MAX_MS")

EVIDENCE = [
    "current LLMs don't have a world model, they can't really plan, "
    "they don't understand the physical world",
    "I don't think scaling up LLMs is going to get us to human-level AI",
]

SENTENCES = [
    "LeCun argues that LLMs lack a world model and will reach AGI by 2030.",
    "LeCun says current LLMs cannot really plan.",
    "He thinks scaling up language models is not enough for human-level AI.",
    "  Leading and trailing spaces should not break offsets.  ",
    "Short one.",
    "Musk says AI will be smarter than any human by next year, and he adds "
    "that the main limit will be electricity and chips rather than software.",
]


@pytest.fixture(scope="module")
def detector():
    # The model is loaded once for the whole test file.
    module = importlib.import_module(MODULE)
    return module.Detector(model_path=MODEL, device=DEVICE)


def check_result(sentence, result):
    """Assert that one result follows every rule in the contract."""
    assert set(result) >= {"supported", "sentence_score", "spans"}
    assert isinstance(result["supported"], bool)
    assert 0.0 <= result["sentence_score"] <= 1.0
    assert result["supported"] == (len(result["spans"]) == 0)

    previous_end = 0
    for span in result["spans"]:
        start, end = span["start"], span["end"]
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start < end <= len(sentence)
        assert 0.0 <= span["score"] <= 1.0
        # Sorted and not overlapping.
        assert start >= previous_end
        previous_end = end
        # No outer whitespace.
        text = sentence[start:end]
        assert text == text.strip()
        # Word boundaries: the characters just outside the span are not
        # letters or digits when the edge of the span is a letter or digit.
        if start > 0 and sentence[start].isalnum():
            assert not sentence[start - 1].isalnum()
        if end < len(sentence) and sentence[end - 1].isalnum():
            assert not sentence[end].isalnum()


@pytest.mark.parametrize("sentence", SENTENCES)
def test_result_format(detector, sentence):
    check_result(sentence, detector.detect(sentence, EVIDENCE))


@pytest.mark.parametrize("sentence", SENTENCES)
def test_same_input_same_output(detector, sentence):
    first = detector.detect(sentence, EVIDENCE)
    second = detector.detect(sentence, EVIDENCE)
    assert first == second


def test_empty_evidence_flags_whole_sentence(detector):
    sentence = SENTENCES[0]
    result = detector.detect(sentence, [])
    check_result(sentence, result)
    assert result["supported"] is False
    assert len(result["spans"]) == 1
    span = result["spans"][0]
    assert sentence[span["start"]:span["end"]] == sentence.strip()
    assert span["score"] == 1.0


@pytest.mark.parametrize("sentence", ["", "   "])
def test_empty_sentence_is_supported(detector, sentence):
    result = detector.detect(sentence, EVIDENCE)
    assert result == {"supported": True, "sentence_score": 0.0, "spans": []}


@pytest.mark.parametrize("sentence", SENTENCES)
def test_higher_threshold_flags_less(detector, sentence):
    # Raising the threshold must never mark more characters as unsupported.
    def flagged_chars(threshold):
        result = detector.detect(sentence, EVIDENCE, threshold=threshold)
        check_result(sentence, result)
        return sum(s["end"] - s["start"] for s in result["spans"])

    counts = [flagged_chars(t) for t in (0.1, 0.5, 0.9)]
    assert counts[0] >= counts[1] >= counts[2]


def test_long_evidence_does_not_fail(detector):
    # Five long segments, far above a 512-token limit.
    long_evidence = [EVIDENCE[0] * 20 for _ in range(5)]
    sentence = SENTENCES[1]
    check_result(sentence, detector.detect(sentence, long_evidence))


@pytest.mark.skipif(MAX_MS is None, reason="set DETECTOR_MAX_MS to run")
def test_speed(detector):
    evidence = [EVIDENCE[0] * 6 for _ in range(5)]
    detector.detect(SENTENCES[0], evidence)  # warm-up call
    start = time.perf_counter()
    for _ in range(10):
        detector.detect(SENTENCES[0], evidence)
    mean_ms = (time.perf_counter() - start) / 10 * 1000
    assert mean_ms <= float(MAX_MS)
