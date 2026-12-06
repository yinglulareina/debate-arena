"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

The debate loop.

For every question the moderator asks, each speaker gets one turn:
  1. retrieve the speaker's own segments (the second speaker is searched
     with the first speaker's statement, so the answer responds to it)
  2. let the local LLM condense the retrieved segments into a few sentences
  3. send every finished sentence to the UI immediately, and to the
     hallucination detector in the background

The engine does not know about HTTP. It reports progress by calling
emit(event) with plain dictionaries, which the server forwards to the
browser. Event types:

  debate_start  speakers and topic
  host          a moderator line (generated text, not checked)
  turn_start    speaker and the numbered evidence for this turn
  sentence      one generated sentence with its citation numbers
  citations     citation numbers for earlier sentences that had none
  verdict       detector result for one sentence (arrives later)
  turn_end      end of a speaker turn
  abstain       the speaker has no relevant statement in the database
  debate_end    why the debate stopped, with timing numbers

Every event has a field "t": seconds since the debate started. A verdict
also has "ms", the time the detector needed for that sentence.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from app import prompts
from app.sentences import SentenceStream, parse_citations

TEMPERATURE = {"strict": 0.2, "rewrite": 0.8}
MAX_TURN_TOKENS = 150      # about 4 sentences of at most 30 words
MAX_TURN_SENTENCES = 4     # hard stop, same limit as in the prompt


@dataclass
class DebateRequest:
    speaker_a: str
    speaker_b: str
    topic: str
    mode: str = "strict"      # "strict" or "rewrite"
    max_rounds: int = 4       # number of moderator questions
    detector: str = ""        # key of the detector to use; "" means the default


def order_evidence(evidence, numbers):
    """
    Evidence in the order the detector receives it: cited excerpts first,
    because the detector drops evidence from the end if the input is too long.
    """
    return ([e for e in evidence if e["n"] in numbers] +
            [e for e in evidence if e["n"] not in numbers])


class DebateEngine:
    def __init__(self, index, llm, detector, speaker_names, top_k=5,
                 min_similarity=0.3, detector_threshold=None, use_bridge=True,
                 detectors=None):
        """
        index: SegmentIndex
        llm: object with stream(system, user, ...) and complete(...)
        detector: object with detect(sentence, evidence, threshold)
        detectors: optional dict from key to detector, chosen per request
        speaker_names: dict from speaker key to display name
        """
        self.index = index
        self.llm = llm
        self.detector = detector
        self.names = speaker_names
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.detector_threshold = detector_threshold
        self.use_bridge = use_bridge
        self.detectors = detectors or {}

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def run(self, request, emit, stopped=lambda: False):
        """Run one debate. Blocks until it ends or stopped() returns True."""
        a, b = request.speaker_a, request.speaker_b
        started = time.perf_counter()
        send = emit

        def emit(event):
            # Stamp every event with the time since the debate started.
            event["t"] = round(time.perf_counter() - started, 2)
            send(event)

        state = {
            "emit": emit,
            "stopped": stopped,
            "started": started,
            "first_sentence": None,   # seconds until the first sentence
            "sentences": 0,
            "detector_ms": [],        # detector time per sentence
            "mode": request.mode,
            "used": {a: set(), b: set()},   # segment ids already cited
            "turn_count": 0,
            # One worker: the detector model handles one sentence at a time.
            "pool": ThreadPoolExecutor(max_workers=1),
            "detector": self.detectors.get(request.detector, self.detector),
        }
        emit({"type": "debate_start", "topic": request.topic, "mode": request.mode,
              "detector": request.detector if request.detector in self.detectors else "",
              "speakers": [{"key": a, "name": self.names[a]},
                           {"key": b, "name": self.names[b]}]})

        questions = [request.topic]   # round 1 uses the topic itself
        asked = []
        order = [a, b]
        empty_rounds = 0
        reason = "max_rounds"
        try:
            for round_number in range(request.max_rounds):
                if stopped():
                    reason = "stopped"
                    break
                if not questions:
                    questions = self.plan(request.topic, a, b, asked)
                if not questions:
                    reason = "no_more_questions"
                    break
                question = questions.pop(0)
                asked.append(question)

                if round_number == 0:
                    line = (f"Welcome. Today {self.names[a]} and {self.names[b]} "
                            f"discuss: {question}")
                else:
                    line = f"Let's move on. {question}"
                emit({"type": "host", "text": line, "question": question})

                first, second = order
                first_text = self.turn(state, first, second, question, "")
                if stopped():
                    reason = "stopped"
                    break
                if first_text and self.use_bridge:
                    self.bridge(state, first, first_text, second, question)
                second_text = self.turn(state, second, first, question, first_text)

                # Stop when the database has nothing more to say.
                if not first_text and not second_text:
                    empty_rounds += 1
                    if empty_rounds >= 2:
                        reason = "no_more_material"
                        break
                else:
                    empty_rounds = 0
                order.reverse()   # the other speaker opens the next round
        finally:
            # Wait for detector results that are still being computed.
            state["pool"].shutdown(wait=not stopped(), cancel_futures=stopped())
        times = state["detector_ms"]
        emit({"type": "debate_end", "reason": reason, "rounds": len(asked),
              "turns": state["turn_count"], "sentences": state["sentences"],
              "seconds": round(time.perf_counter() - started, 2),
              "first_sentence_seconds": state["first_sentence"],
              "detector_ms_mean": round(sum(times) / len(times), 1) if times else None,
              "detector_ms_max": round(max(times), 1) if times else None})

    # ------------------------------------------------------------------
    # one speaker turn
    # ------------------------------------------------------------------
    def retrieve(self, state, speaker, query):
        """Search the speaker's segments and number the ones that are relevant."""
        hits = self.index.search(speaker, query, k=self.top_k,
                                 exclude_ids=state["used"][speaker])
        evidence = []
        for segment, similarity in hits:
            if similarity < self.min_similarity:
                continue
            evidence.append({
                "n": len(evidence) + 1,
                "id": segment.id,
                "source_type": segment.source_type,
                "title": segment.title,
                "url": segment.citation_url(),
                "page_url": segment.url,
                "passage_url": segment.passage_url(),
                "source_file": segment.source_file(),
                "video_id": segment.video_id,
                "start_sec": segment.start_sec,
                "date": segment.date,
                "text": segment.text,
                "similarity": round(similarity, 3),
            })
        return evidence

    def turn(self, state, speaker, opponent, question, opponent_text):
        """Generate one turn. Returns its text, or "" if the speaker abstains."""
        emit = state["emit"]
        name = self.names[speaker]
        # The opponent's statement is part of the query, so the retrieved
        # segments are the ones that respond to it.
        query = f"{question} {opponent_text}".strip()
        evidence = self.retrieve(state, speaker, query)
        if not evidence:
            emit({"type": "abstain", "speaker": speaker,
                  "text": f"{name} has not addressed this in our sources."})
            return ""

        state["turn_count"] += 1
        turn_id = state["turn_count"]
        emit({"type": "turn_start", "turn_id": turn_id, "speaker": speaker,
              "name": name, "evidence": evidence})

        system, user = prompts.turn_prompt(
            name, question, self.names[opponent], opponent_text, evidence, state["mode"])
        stream = SentenceStream()
        sentences = []
        cited = set()
        uncited = []   # ids of sentences still waiting for a citation

        def handle(raw):
            text, numbers = parse_citations(raw, len(evidence))
            if not text:
                return
            sentence_id = len(sentences) + 1
            sentences.append(text)
            cited.update(numbers)
            emit({"type": "sentence", "turn_id": turn_id, "sentence_id": sentence_id,
                  "speaker": speaker, "text": text, "citations": numbers})
            state["sentences"] += 1
            if state["first_sentence"] is None:
                state["first_sentence"] = round(time.perf_counter() - state["started"], 2)
            self.check(state, turn_id, sentence_id, text, numbers, evidence)
            # The model often copies two or three sentences from one excerpt
            # and puts the marker only after the last one. The sentences
            # before it belong to the same excerpt.
            if not numbers:
                uncited.append(sentence_id)
            elif uncited:
                emit({"type": "citations", "turn_id": turn_id,
                      "sentence_ids": list(uncited), "citations": numbers})
                uncited.clear()

        abstained = False
        full = False
        for chunk in self.llm.stream(system, user, task="turn",
                                     temperature=TEMPERATURE[state["mode"]],
                                     max_tokens=MAX_TURN_TOKENS):
            if state["stopped"]():
                break
            for raw in stream.feed(chunk):
                if prompts.NOT_ADDRESSED in raw.upper() and not sentences:
                    abstained = True
                    break
                handle(raw)
                if len(sentences) >= MAX_TURN_SENTENCES:
                    full = True
                    break
            if abstained or full:
                break
        if not abstained and not full:
            rest = stream.flush()
            if prompts.NOT_ADDRESSED in rest.upper() and not sentences:
                abstained = True
            # A rest without end punctuation was cut off by the token limit;
            # an unfinished sentence is not shown.
            elif rest and (not sentences or rest.rstrip(' "\u201d)]')[-1:] in ".!?"):
                handle(rest)

        if abstained or not sentences:
            emit({"type": "abstain", "speaker": speaker, "turn_id": turn_id,
                  "text": f"{name} has not addressed this in our sources."})
            return ""

        # Do not reuse the segments this turn was built on. If the model
        # cited nothing, count all retrieved segments as used.
        used_numbers = cited or {item["n"] for item in evidence}
        state["used"][speaker].update(
            item["id"] for item in evidence if item["n"] in used_numbers)
        emit({"type": "turn_end", "turn_id": turn_id, "speaker": speaker})
        return " ".join(sentences)

    # ------------------------------------------------------------------
    # detector, moderator, planning
    # ------------------------------------------------------------------
    def check(self, state, turn_id, sentence_id, text, numbers, evidence):
        """Run the detector in the background and emit a verdict event."""
        texts = [e["text"] for e in order_evidence(evidence, numbers)]
        emit = state["emit"]

        def work():
            event = {"type": "verdict", "turn_id": turn_id, "sentence_id": sentence_id}
            begin = time.perf_counter()
            detector = state["detector"]
            # Send every span down to the lower of the server's limit and the
            # detector's own threshold, so the slider can go down to it.
            threshold = self.detector_threshold
            own = getattr(detector, "threshold", None)
            if threshold is not None and own is not None:
                threshold = min(threshold, own)
            try:
                event.update(detector.detect(text, texts, threshold=threshold))
            except Exception as error:
                event["error"] = str(error)
            event["ms"] = round((time.perf_counter() - begin) * 1000, 1)
            state["detector_ms"].append(event["ms"])
            emit(event)

        state["pool"].submit(work)

    def bridge(self, state, first, first_text, second, question):
        """Moderator line that hands over to the second speaker."""
        system, user = prompts.bridge_prompt(
            self.names[first], first_text, self.names[second], question)
        try:
            text = self.llm.complete(system, user, task="bridge",
                                     temperature=0.5, max_tokens=50).strip()
        except Exception:
            text = ""
        # Keep only the first line in case the model writes more.
        text = text.splitlines()[0].strip().strip('"') if text else ""
        if not text:
            text = f"{self.names[second]}, your response?"
        state["emit"]({"type": "host", "text": text, "question": question})

    def plan(self, topic, a, b, asked):
        """Ask the LLM for follow-up questions both speakers can answer."""
        system, user = prompts.plan_prompt(topic, self.names[a], self.names[b], asked)
        try:
            text = self.llm.complete(system, user, task="plan",
                                     temperature=0.7, max_tokens=200)
        except Exception:
            return []
        questions = []
        for line in text.splitlines():
            line = line.strip().lstrip("-*0123456789.) ").strip()
            if not line.endswith("?") or line in asked or line in questions:
                continue
            # Keep a question only if both speakers have material on it.
            if all(self.has_material(speaker, line) for speaker in (a, b)):
                questions.append(line)
        return questions[:4]

    def has_material(self, speaker, query):
        hits = self.index.search(speaker, query, k=1)
        return bool(hits) and hits[0][1] >= self.min_similarity
