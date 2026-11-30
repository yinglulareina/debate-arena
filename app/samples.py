"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Collect generated sentences together with their evidence.

The detector side needs real examples of what the app sends to the
detector: one generated sentence plus the retrieved segments. The same
records are the starting point of the in-domain test set, so they follow the
format in docs/LABELING.md with an empty "spans" list for the annotators to
fill in.
"""

from app.debate import DebateRequest, order_evidence


def samples_from_events(events, request):
    """Turn the events of one debate into one record per generated sentence."""
    turns = {}        # turn_id -> turn_start event
    sentences = {}    # (turn_id, sentence_id) -> record
    for event in events:
        kind = event["type"]
        if kind == "turn_start":
            turns[event["turn_id"]] = event
        elif kind == "sentence":
            sentences[(event["turn_id"], event["sentence_id"])] = {
                "speaker": event["speaker"],
                "sentence": event["text"],
                "citations": list(event["citations"]),
                "turn_id": event["turn_id"],
            }
        elif kind == "citations":
            # Sentences without a marker took the marker of the next sentence.
            for sentence_id in event["sentence_ids"]:
                sentences[(event["turn_id"], sentence_id)]["citations"] = list(event["citations"])

    records = []
    for (turn_id, _), item in sorted(sentences.items()):
        ordered = order_evidence(turns[turn_id]["evidence"], item["citations"])
        records.append({
            "speaker": item["speaker"],
            "mode": request.mode,
            "topic": request.topic,
            "sentence": item["sentence"],
            # Same order and content as the detector input.
            "evidence": [e["text"] for e in ordered],
            "evidence_types": [e["source_type"] for e in ordered],
            "evidence_urls": [e["url"] for e in ordered],
            "cited": len(item["citations"]),   # the first `cited` items were cited
            "spans": [],
            "annotator": "",
        })
    return records


def collect_samples(engine, requests, progress=None, existing=()):
    """
    Run several debates and return the new records with unique ids.

    requests: list of DebateRequest.
    progress: optional function called with a text line after each debate.
    existing: records from earlier runs. Their ids are not reused, and a
        sentence that is already there (same speaker, mode and text) is
        skipped.
    """
    counters = {}
    seen = set()
    for record in existing:
        number = int(record["id"].rsplit("-", 1)[1])
        counters[record["speaker"]] = max(counters.get(record["speaker"], 0), number)
        seen.add((record["speaker"], record["mode"], record["sentence"]))

    records = []
    for request in requests:
        events = []
        engine.run(request, events.append)
        added = 0
        for record in samples_from_events(events, request):
            key = (record["speaker"], record["mode"], record["sentence"])
            if key in seen:
                continue
            seen.add(key)
            counters[record["speaker"]] = counters.get(record["speaker"], 0) + 1
            record_id = f"{record['speaker']}-{counters[record['speaker']]:04d}"
            records.append({"id": record_id, **record})
            added += 1
        if progress:
            progress(f"{request.speaker_a} / {request.speaker_b} [{request.mode}] "
                     f"{request.topic!r}: {added} new sentences")
    return records


def make_requests(pairs_and_topics, modes=("strict", "rewrite"), rounds=2):
    """Build one DebateRequest per (pair, topic, mode)."""
    return [DebateRequest(a, b, topic, mode, rounds)
            for a, b, topic in pairs_and_topics for mode in modes]
