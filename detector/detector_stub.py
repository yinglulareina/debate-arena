"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Stub hallucination detector.

This class has the same interface as the real detector (see
docs/INTERFACE.md) but does not load any model. It returns made-up spans so
that the retrieval, generation and UI code can be developed before the
trained model is ready. The output is deterministic: the same sentence always
gives the same result, which keeps the UI stable while debugging.
"""

import hashlib
import random
import re
import time


class Detector:
    # Used when the caller does not pass a threshold.
    DEFAULT_THRESHOLD = 0.5

    def __init__(self, model_path=None, device="cpu", threshold=None, delay=0.1):
        """
        model_path, device: ignored by the stub, kept for interface parity.
        threshold: default decision threshold for detect().
        delay: seconds to sleep in each call, to imitate model latency.
        """
        self.model_path = model_path
        self.device = device
        self.threshold = self.DEFAULT_THRESHOLD if threshold is None else threshold
        self.delay = delay

    def detect(self, sentence, evidence, threshold=None):
        """
        Check one generated sentence against the retrieved evidence.

        sentence: str, one generated sentence.
        evidence: list of str, text of the retrieved segments.
        threshold: optional float that overrides the default threshold.

        Returns a dict with keys "supported", "sentence_score" and "spans".
        Each span has character offsets "start" and "end" into `sentence`
        (end is exclusive) and a "score" in [0, 1].
        """
        if threshold is None:
            threshold = self.threshold
        if self.delay > 0:
            time.sleep(self.delay)

        # Corner case: nothing to check.
        if not sentence.strip():
            return {"supported": True, "sentence_score": 0.0, "spans": []}

        # (start, end) character offsets of every word in the sentence.
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", sentence)]

        # Corner case: no evidence means nothing can be supported, so the
        # whole sentence (without outer whitespace) becomes one span.
        if not evidence:
            span = {"start": words[0][0], "end": words[-1][1], "score": 1.0}
            return {"supported": False, "sentence_score": 1.0, "spans": [span]}

        # Seed the random generator with a hash of the sentence so the same
        # sentence always produces the same fake result.
        seed = int(hashlib.md5(sentence.encode("utf-8")).hexdigest(), 16)
        rng = random.Random(seed)

        # About one sentence in three gets a fake unsupported span.
        if rng.random() < 0.35:
            length = min(len(words), rng.randint(2, 5))
            first = rng.randint(0, len(words) - length)
            score = round(rng.uniform(0.55, 0.99), 2)
            candidate = {
                "start": words[first][0],
                "end": words[first + length - 1][1],
                "score": score,
            }
        else:
            score = round(rng.uniform(0.01, 0.30), 2)
            candidate = None

        spans = []
        if candidate is not None and candidate["score"] >= threshold:
            spans.append(candidate)

        return {
            "supported": len(spans) == 0,
            "sentence_score": score,
            "spans": spans,
        }
