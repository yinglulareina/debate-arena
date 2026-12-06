"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Tests for the index, the debate engine and the HTTP stream. They use the
invented sample data, the hash embedder, the scripted LLM and the stub
detector, so no model has to be downloaded.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import ROOT, load_settings
from app.debate import DebateEngine, DebateRequest
from app.embed import HashEmbedder
from app.index import SegmentIndex
from app.llm import FakeLLM
from app.schema import Segment
from detector.detector_stub import Detector


@pytest.fixture(scope="module")
def sample():
    with open(ROOT / "config" / "sample_data.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture()
def index(sample):
    index = SegmentIndex(None, HashEmbedder())
    index.add([Segment.from_dict(s) for s in sample["segments"]])
    return index


def run_debate(index, sample, llm=None, **request):
    names = {k: v["name"] for k, v in sample["speakers"].items()}
    engine = DebateEngine(index, llm or FakeLLM(), Detector(delay=0), names,
                          min_similarity=0.05)
    events = []
    engine.run(DebateRequest("alex", "blake", **request), events.append)
    return events


def test_index_search_is_per_speaker(index):
    assert index.counts() == {"alex": 12, "blake": 12}
    hits = index.search("alex", "open research and shared models", k=3)
    assert len(hits) == 3
    assert all(segment.speaker == "alex" for segment, _ in hits)
    assert "Open research" in hits[0][0].text
    # Similarities are sorted and a used segment can be excluded.
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    again = index.search("alex", "open research and shared models", k=3,
                         exclude_ids=[hits[0][0].id])
    assert hits[0][0].id not in [segment.id for segment, _ in again]


def test_topic_suggestions(index, sample):
    from app.topics import match_chapters, suggest_topics
    assert index.chapters("alex") == {
        "Limits of scaling": 4, "Open research": 2, "Regulation": 2,
        "World models": 2, "Jobs and education": 2}

    matches = match_chapters(index, "alex", "blake", min_similarity=0.3)
    pairs = {(m["a"], m["b"]) for m in matches}
    # Titles that share their main words are paired; unrelated ones are not.
    assert pairs == {("Regulation", "Regulation and rules"),
                     ("Limits of scaling", "Scaling"),
                     ("Jobs and education", "Jobs and automation"),
                     ("Open research", "Open models")}
    assert [m["similarity"] for m in matches] == sorted(
        (m["similarity"] for m in matches), reverse=True)
    assert match_chapters(index, "alex", "blake", min_similarity=0.999) == []
    assert len(match_chapters(index, "alex", "blake", limit=2, min_similarity=0.3)) == 2

    names = {k: v["name"] for k, v in sample["speakers"].items()}
    plain = suggest_topics(index, "alex", "blake", names, min_similarity=0.3)
    assert all(t["topic"] in (t["a"], t["b"]) for t in plain)

    # With an LLM the model pairs the titles and writes the questions.
    phrased = suggest_topics(index, "alex", "blake", names, llm=FakeLLM())
    assert {(t["a"], t["b"]) for t in phrased} == {
        ("Regulation", "Regulation and rules"), ("Limits of scaling", "Scaling"),
        ("Jobs and education", "Jobs and automation"), ("Open research", "Open models")}
    assert all(t["topic"].endswith("?") for t in phrased)

    # The result does not depend on the order in which segments were added.
    # In the sample data "Open models" is equally similar to "Open research"
    # and "World models"; the tie must always be broken the same way.
    shuffled = SegmentIndex(None, HashEmbedder())
    shuffled.add([Segment.from_dict(s) for s in reversed(sample["segments"])])
    assert match_chapters(shuffled, "alex", "blake", min_similarity=0.3) == matches
    assert suggest_topics(shuffled, "alex", "blake", names, min_similarity=0.3) == plain

    class SloppyLLM(FakeLLM):
        """Returns an invented title, a repeated title, a bad line and one good line."""
        def complete(self, system, user, **options):
            return ("Space travel | Scaling | Is space next?\n"
                    "1. \"Regulation\" | Regulation and rules | no question here\n"
                    "Regulation | Safety | Used twice?\n"
                    "just some text\n"
                    "open research | OPEN MODELS | question: Should research be open?")
    kept = suggest_topics(index, "alex", "blake", names, llm=SloppyLLM())
    assert [(t["a"], t["b"], t["topic"]) for t in kept] == [
        ("Open research", "Open models", "Should research be open?"),
        ("Regulation", "Regulation and rules", "Regulation")]
    # Topics are sorted by how much material both speakers have on them, and
    # a topic without enough material is dropped.
    assert [t["support"] for t in kept] == sorted((t["support"] for t in kept), reverse=True)
    assert suggest_topics(index, "alex", "blake", names, llm=SloppyLLM(), min_support=0.99) == []

    class SilentLLM(FakeLLM):
        def complete(self, system, user, **options):
            return "I cannot do that."
    fallback = suggest_topics(index, "alex", "blake", names, llm=SilentLLM(), min_similarity=0.3)
    assert [t["topic"] for t in fallback] == [t["topic"] for t in plain]


def test_debate_event_sequence(index, sample):
    events = run_debate(index, sample, topic="Will scaling language models be enough?",
                        max_rounds=2)
    types = [e["type"] for e in events]
    assert types[0] == "debate_start" and types[-1] == "debate_end"
    assert events[-1]["rounds"] == 2

    turns = [e for e in events if e["type"] == "turn_start"]
    # Two rounds, two speakers each; the second round starts with the other speaker.
    assert [t["speaker"] for t in turns] == ["alex", "blake", "blake", "alex"]

    sentences = [e for e in events if e["type"] == "sentence"]
    verdicts = [e for e in events if e["type"] == "verdict"]
    assert sentences and len(sentences) == len(verdicts)
    assert {(v["turn_id"], v["sentence_id"]) for v in verdicts} == {
        (s["turn_id"], s["sentence_id"]) for s in sentences}

    for turn in turns:
        numbers = [item["n"] for item in turn["evidence"]]
        assert numbers == list(range(1, len(numbers) + 1))
        for s in (s for s in sentences if s["turn_id"] == turn["turn_id"]):
            assert "[" not in s["text"]                      # markers are removed
            assert s["citations"] and set(s["citations"]) <= set(numbers)

    for v in verdicts:
        assert "error" not in v
        assert v["supported"] == (len(v["spans"]) == 0)


def test_timing_and_source_links(index, sample):
    events = run_debate(index, sample, topic="open models", max_rounds=1)
    # Every event is stamped with the time since the start, in order.
    stamps = [e["t"] for e in events]
    assert stamps == sorted(stamps) and stamps[0] >= 0
    end = events[-1]
    sentences = [e for e in events if e["type"] == "sentence"]
    verdicts = [e for e in events if e["type"] == "verdict"]
    assert end["sentences"] == len(sentences) and end["turns"] == 2
    assert 0 <= end["first_sentence_seconds"] <= end["seconds"]
    assert all(v["ms"] >= 0 for v in verdicts)
    assert end["detector_ms_max"] >= end["detector_ms_mean"] >= 0

    # Every piece of evidence can be traced back to its source.
    for turn in (e for e in events if e["type"] == "turn_start"):
        for item in turn["evidence"]:
            assert item["id"] and item["page_url"].startswith("https://")
            assert set(item) >= {"passage_url", "source_file", "url"}

    segment = Segment(id="x-lex-v-0001", speaker="x", source_type="podcast", title="T",
                      url="https://lexfridman.com/some-guest-transcript/",
                      text="Well, it's a long-term bet on open-source platforms and more words here.",
                      start_sec=75.0, video_id="abc123def45")
    assert segment.source_file() == "lex/some-guest-transcript.html"
    assert segment.citation_url() == "https://www.youtube.com/watch?v=abc123def45&t=75s"
    assert segment.passage_url() == (
        "https://lexfridman.com/some-guest-transcript/#:~:text="
        "Well%2C%20it%27s%20a%20long%2Dterm%20bet%20on%20open%2Dsource%20platforms")
    post = Segment(id="x-x-1", speaker="x", source_type="tweet", title="Post on X",
                   url="https://x.com/x/status/1", text="A post.")
    assert post.passage_url() == "" and post.source_file() == ""


def test_segments_are_not_reused(index, sample):
    events = run_debate(index, sample, topic="Will scaling language models be enough?",
                        max_rounds=3)
    cited = {"alex": [], "blake": []}
    turns = {e["turn_id"]: e for e in events if e["type"] == "turn_start"}
    for s in (e for e in events if e["type"] == "sentence"):
        evidence = {item["n"]: item["id"] for item in turns[s["turn_id"]]["evidence"]}
        cited[s["speaker"]].extend(evidence[n] for n in s["citations"])
    for speaker, ids in cited.items():
        assert len(ids) == len(set(ids)), f"{speaker} cited a segment twice"


def test_abstain_when_nothing_relevant(index, sample):
    names = {k: v["name"] for k, v in sample["speakers"].items()}
    engine = DebateEngine(index, FakeLLM(), Detector(delay=0), names, min_similarity=0.99)
    events = []
    engine.run(DebateRequest("alex", "blake", "zebra migration patterns", max_rounds=4),
               events.append)
    types = [e["type"] for e in events]
    # Both speakers abstain, and no follow-up question has material either.
    assert "turn_start" not in types and types.count("abstain") == 2
    assert events[-1]["reason"] == "no_more_questions"


def test_llm_says_not_addressed(index, sample):
    class RefusingLLM(FakeLLM):
        def stream(self, system, user, task="turn", **options):
            if task == "turn":
                yield "NOT ADDRESSED"
            else:
                yield from super().stream(system, user, task=task, **options)

    events = run_debate(index, sample, llm=RefusingLLM(), topic="open models", max_rounds=1)
    assert not [e for e in events if e["type"] == "sentence"]
    assert [e["type"] for e in events].count("abstain") == 2


def test_long_and_unfinished_turns(index, sample):
    class RamblingLLM(FakeLLM):
        """Two sentences per citation, then an unfinished sentence."""
        def stream(self, system, user, task="turn", **options):
            if task != "turn":
                yield from super().stream(system, user, task=task, **options)
                return
            yield "First point. Second point [1]. Third point [2]. And this one is cut"

    events = run_debate(index, sample, llm=RamblingLLM(), topic="open models", max_rounds=1)
    first_turn = [e for e in events if e["type"] == "sentence" and e["turn_id"] == 1]
    # The unfinished last sentence is dropped.
    assert [e["text"] for e in first_turn] == ["First point.", "Second point.", "Third point."]
    assert [e["citations"] for e in first_turn] == [[], [1], [2]]
    # The uncited first sentence gets the citation of the sentence after it.
    updates = [e for e in events if e["type"] == "citations" and e["turn_id"] == 1]
    assert [(u["sentence_ids"], u["citations"]) for u in updates] == [([1], [1])]

    class EndlessLLM(FakeLLM):
        def stream(self, system, user, task="turn", **options):
            if task != "turn":
                yield from super().stream(system, user, task=task, **options)
                return
            for i in range(50):
                yield f"Sentence number {i} is here [1]. "

    events = run_debate(index, sample, llm=EndlessLLM(), topic="open models", max_rounds=1)
    per_turn = [e for e in events if e["type"] == "sentence" and e["turn_id"] == 1]
    assert len(per_turn) == 4   # hard limit on sentences per turn


def test_collect_samples(index, sample):
    from app.samples import collect_samples, make_requests
    names = {k: v["name"] for k, v in sample["speakers"].items()}
    engine = DebateEngine(index, FakeLLM(), Detector(delay=0), names, min_similarity=0.05)
    requests = make_requests([("alex", "blake", "open models")], rounds=1)
    assert [r.mode for r in requests] == ["strict", "rewrite"]

    lines = []
    records = collect_samples(engine, requests, progress=lines.append)
    assert len(lines) == 2 and records
    assert len({r["id"] for r in records}) == len(records)
    assert {r["mode"] for r in records} == {"strict", "rewrite"}
    texts = {s["text"]: s["speaker"] for s in sample["segments"]}
    for record in records:
        assert record["spans"] == [] and record["annotator"] == ""
        assert record["id"].startswith(record["speaker"] + "-")
        assert len(record["evidence"]) == len(record["evidence_types"]) == len(record["evidence_urls"])
        # All evidence belongs to the speaker of the sentence.
        assert all(texts[text] == record["speaker"] for text in record["evidence"])
        # The scripted LLM copies the first sentence of the cited excerpt,
        # so the cited excerpt must come first in the evidence list.
        assert record["cited"] == 1
        assert record["evidence"][0].startswith(record["sentence"].rstrip("."))

    # A second run continues the ids and skips sentences that already exist.
    again = collect_samples(engine, requests, existing=records)
    assert again == []
    other = make_requests([("alex", "blake", "regulation and rules")], modes=("strict",), rounds=1)
    more = collect_samples(engine, other, existing=records)
    assert more and not {r["id"] for r in more} & {r["id"] for r in records}
    assert not {(r["speaker"], r["mode"], r["sentence"]) for r in more} & {
        (r["speaker"], r["mode"], r["sentence"]) for r in records}


def test_stop_flag_ends_debate(index, sample):
    names = {k: v["name"] for k, v in sample["speakers"].items()}
    engine = DebateEngine(index, FakeLLM(), Detector(delay=0), names, min_similarity=0.05)
    events = []
    engine.run(DebateRequest("alex", "blake", "open models", max_rounds=10),
               events.append, stopped=lambda: len(events) > 5)
    assert (events[-1]["type"], events[-1]["reason"], events[-1]["rounds"]) == (
        "debate_end", "stopped", 1)


def test_detector_per_request(index, sample):
    """A request can name another loaded detector; unknown names use the default."""
    class FlagAll:
        threshold = 0.2
        seen = []

        def detect(self, sentence, evidence, threshold=None):
            self.seen.append(threshold)
            return {"supported": False, "sentence_score": 0.9,
                    "spans": [{"start": 0, "end": len(sentence.rstrip(".")), "score": 0.9}]}

    names = {k: v["name"] for k, v in sample["speakers"].items()}
    alt = FlagAll()
    engine = DebateEngine(index, FakeLLM(), Detector(delay=0), names, min_similarity=0.05,
                          detector_threshold=0.3, detectors={"alt": alt})
    events = []
    engine.run(DebateRequest("alex", "blake", "open models", max_rounds=1, detector="alt"),
               events.append)
    verdicts = [e for e in events if e["type"] == "verdict"]
    assert verdicts and all(not v["supported"] for v in verdicts)
    assert events[0]["detector"] == "alt"
    # Spans are sent down to the detector's own threshold when it is lower.
    assert set(alt.seen) == {0.2}

    events = []
    engine.run(DebateRequest("alex", "blake", "open models", max_rounds=1, detector="other"),
               events.append)
    assert events[0]["detector"] == "" and len(alt.seen) == len(verdicts)


def test_http_stream(monkeypatch):
    monkeypatch.setenv("DEBATE_FAKE", "1")
    from app.server import create_app
    with TestClient(create_app(load_settings())) as client:
        config = client.get("/api/config").json()
        assert [s["key"] for s in config["speakers"]] == ["alex", "blake"]
        assert config["entries"] == 24 and config["sample_mode"] is True
        assert config["demo"] == {"a": "alex", "b": "blake", "mode": "rewrite", "rounds": 2,
                                  "topic": "Should powerful models be open?"}

        topics = client.get("/api/topics", params={"a": "alex", "b": "blake"}).json()["topics"]
        assert topics and all(t["topic"].endswith("?") for t in topics)
        assert client.get("/api/topics", params={"a": "alex", "b": "alex"}).status_code == 400

        bad = client.get("/api/debate", params={"a": "alex", "b": "alex", "topic": "open models"})
        assert bad.status_code == 400
        assert [d["key"] for d in config["detectors"]] == ["detector_stub"]
        unknown = client.get("/api/debate", params={
            "a": "alex", "b": "blake", "topic": "open models", "detector": "nope"})
        assert unknown.status_code == 400

        response = client.get("/api/debate", params={
            "a": "alex", "b": "blake", "topic": "Should powerful models be open?",
            "rounds": 1})
        assert response.status_code == 200
        names = [line.split(": ", 1)[1] for line in response.text.splitlines()
                 if line.startswith("event: ")]
        assert names[0] == "debate_start" and names[-1] == "debate_end"
        assert "sentence" in names and "verdict" in names
        payloads = [json.loads(line.split(": ", 1)[1]) for line in response.text.splitlines()
                    if line.startswith("data: ")]
        assert all("type" in p for p in payloads)
