"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Trained hallucination detector: ModernBERT-base fine-tuned on RAGTruth for
token classification (scripts/train_detector.py).

The model reads [CLS] sentence [SEP] evidence [SEP] (built by
detector/align.py, the same code used in training) and gives every token of
the sentence a probability of being unsupported.

By default all evidence segments are joined into one input, separated by
blank lines (evidence_mode="joined", D28). This was the better mode on a
simulation of app input built from the RAGTruth validation set.

evidence_mode="separate" pairs the sentence with each segment on its own,
runs all pairs in one batch, and counts a word as supported if any segment
supports it:

    word score = min over segments of (max over the word's tokens)

It is kept for the post-hoc analysis in D28: it did better on the labelled
in-domain set, but that set is our test set, so it was not chosen from it.

detect() then turns word scores into the result in docs/INTERFACE.md: words
above the threshold are unsupported, neighbouring unsupported words are
merged into one span, punctuation at the edges is dropped, and offsets are
characters in the original sentence.

The default threshold was tuned on the RAGTruth validation set and is
stored in the model's config.json as "detector_threshold", so callers do
not need to know it.
"""

import re
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from detector.align import encode

ROOT = Path(__file__).resolve().parent.parent
# Run 2 is the main model (D29); run 1 stays in weights/detector-run1.
# weights/ is not in git: without the local folder, the same model is
# downloaded from the Hugging Face Hub (public) on first use.
LOCAL_MODEL = ROOT / "weights" / "detector-run2"
HUB_MODEL = "Yongxuan-Gloria/debate-arena-detector"
DEFAULT_MODEL = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else HUB_MODEL
FALLBACK_THRESHOLD = 0.5  # only used if the model has no tuned threshold
MAX_LENGTH = 1024         # same limit as in training
WORD_RE = re.compile(r"\S+")


class Detector:
    def __init__(self, model_path=None, device="cpu", threshold=None,
                 evidence_mode="joined"):
        """
        model_path: local folder or Hugging Face Hub id of the trained model.
        device: "cuda", "mps" or "cpu".
        threshold: probability above which a word is unsupported. None means
            the value tuned on the validation set.
        evidence_mode: "joined" (default) puts all segments into one input;
            "separate" checks each segment on its own (D28).
        """
        if evidence_mode not in ("separate", "joined"):
            raise ValueError(f"unknown evidence_mode: {evidence_mode}")
        name = model_path or DEFAULT_MODEL
        self.device = device
        self.evidence_mode = evidence_mode
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForTokenClassification.from_pretrained(name)
        self.model.to(device).eval()
        if str(device).startswith("cuda"):
            # Half precision is about twice as fast on a T4; scores change
            # only in the third decimal.
            self.model.half()
        tuned = getattr(self.model.config, "detector_threshold", None)
        self.threshold = threshold if threshold is not None else (tuned or FALLBACK_THRESHOLD)

    def fit(self, sentence, evidence):
        """
        Encode one (sentence, evidence list) pair within MAX_LENGTH. If it is
        too long, drop evidence from the end (least relevant first). If even
        the first segment alone is too long, cut that segment. The sentence
        is never cut.
        """
        for keep in range(len(evidence), 0, -1):
            enc = encode(self.tokenizer, sentence, evidence[:keep], max_length=MAX_LENGTH)
            if enc is not None:
                return enc
        return self.tokenizer(sentence, evidence[0], return_offsets_mapping=True,
                              truncation="only_second", max_length=MAX_LENGTH)

    @torch.inference_mode()
    def token_probs(self, encodings):
        """P(unsupported) for every token of every encoding, in one batch."""
        width = max(len(e["input_ids"]) for e in encodings)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(encodings), width), pad, dtype=torch.long)
        mask = torch.zeros((len(encodings), width), dtype=torch.long)
        for row, e in enumerate(encodings):
            n = len(e["input_ids"])
            ids[row, :n] = torch.tensor(e["input_ids"])
            mask[row, :n] = 1
        logits = self.model(input_ids=ids.to(self.device),
                            attention_mask=mask.to(self.device)).logits
        probs = torch.softmax(logits.float(), dim=-1)[..., 1].cpu().tolist()
        return [p[:len(e["input_ids"])] for p, e in zip(probs, encodings)]

    def word_scores(self, sentence, evidence):
        """Return [(start, end, score)] for every word of the sentence."""
        if self.evidence_mode == "joined":
            encodings = [self.fit(sentence, evidence)]
        else:
            encodings = [self.fit(sentence, [segment]) for segment in evidence]
        probs = self.token_probs(encodings)

        # Character -> word index. Spaces belong to no word; ModernBERT
        # offsets include the space before a word, so this matters.
        words = [m.span() for m in WORD_RE.finditer(sentence)]
        char_word = [None] * len(sentence)
        for w, (start, end) in enumerate(words):
            for i in range(start, end):
                char_word[i] = w

        per_segment = []
        for enc, token_probs in zip(encodings, probs):
            scores = [0.0] * len(words)
            for seq_id, (a, b), p in zip(enc.sequence_ids(), enc["offset_mapping"], token_probs):
                if seq_id != 0:
                    continue  # special and evidence tokens
                for w in {char_word[i] for i in range(a, b) if char_word[i] is not None}:
                    scores[w] = max(scores[w], p)
            per_segment.append(scores)

        # Supported if any segment supports the word.
        return [(start, end, min(scores[w] for scores in per_segment))
                for w, (start, end) in enumerate(words)]

    def detect(self, sentence, evidence, threshold=None):
        """
        Check one generated sentence against the retrieved evidence.
        Returns {"supported", "sentence_score", "spans"} (docs/INTERFACE.md).
        """
        if threshold is None:
            threshold = self.threshold
        if not sentence.strip():
            return {"supported": True, "sentence_score": 0.0, "spans": []}

        evidence = [e for e in evidence if e and e.strip()]
        if not evidence:
            start = len(sentence) - len(sentence.lstrip())
            end = len(sentence.rstrip())
            return {"supported": False, "sentence_score": 1.0,
                    "spans": [{"start": start, "end": end, "score": 1.0}]}

        words = self.word_scores(sentence, evidence)
        sentence_score = round(max(score for _, _, score in words), 4)

        # Merge runs of neighbouring unsupported words.
        runs, current = [], None
        for start, end, score in words:
            if score > threshold:
                current = [current[0], end, max(current[2], score)] if current else [start, end, score]
            elif current:
                runs.append(current)
                current = None
        if current:
            runs.append(current)

        spans = []
        for start, end, score in runs:
            # Drop punctuation at the edges ("2030." -> "2030").
            while start < end and not sentence[start].isalnum():
                start += 1
            while end > start and not sentence[end - 1].isalnum():
                end -= 1
            if start < end:
                spans.append({"start": start, "end": end, "score": round(score, 4)})

        return {"supported": not spans, "sentence_score": sentence_score, "spans": spans}
