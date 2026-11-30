"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Tests for sentence splitting of streamed text and citation parsing.
"""

from app.sentences import SentenceStream, parse_citations


def stream_all(text, size=3):
    """Feed text in small pieces, as an LLM stream would deliver it."""
    stream = SentenceStream()
    out = []
    for i in range(0, len(text), size):
        out.extend(stream.feed(text[i:i + size]))
    rest = stream.flush()
    return out + ([rest] if rest else [])


def test_split_with_citations_after_period():
    text = "LLMs lack a world model. [2] They cannot plan [1][3]. That is my view."
    assert stream_all(text) == [
        "LLMs lack a world model. [2]", "They cannot plan [1][3].", "That is my view."]


def test_no_split_on_abbreviations_and_numbers():
    text = "The U.S. spent 3.5 billion vs. 2 billion, e.g. on chips [1]. Dr. Smith agrees [2]."
    assert stream_all(text) == [
        "The U.S. spent 3.5 billion vs. 2 billion, e.g. on chips [1].",
        "Dr. Smith agrees [2]."]


def test_sentence_is_released_only_when_complete():
    stream = SentenceStream()
    assert stream.feed("I think this is true") == []
    assert stream.feed(" [1].") == []          # the next sentence has not started
    assert stream.feed(" And") == ["I think this is true [1]."]
    assert stream.flush() == "And"


def test_parse_citations():
    assert parse_citations("LLMs lack a world model [2][5].", 5) == (
        "LLMs lack a world model.", [2, 5])
    assert parse_citations("They cannot plan. [1, 3]", 5) == ("They cannot plan.", [1, 3])
    # Numbers that do not match an excerpt are dropped.
    assert parse_citations("No support [9].", 5) == ("No support.", [])
    assert parse_citations("Plain sentence.", 5) == ("Plain sentence.", [])
