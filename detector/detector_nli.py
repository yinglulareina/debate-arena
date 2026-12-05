"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Baseline hallucination detector built on a pretrained NLI model.

This is the sentence-level baseline named in the proposal. It is NOT trained
by us: it uses a public natural language inference (NLI) model as it is. An
NLI model reads a premise and a hypothesis and predicts entailment, neutral
or contradiction. We use each retrieved segment as the premise and the
generated sentence as the hypothesis:

    unsupported score = 1 - max over segments of P(entailment)

A sentence is supported if at least one segment entails it. To give a rough
location inside an unsupported sentence, the sentence is cut into clauses
and each clause is checked in the same way.

The class has the same interface as the trained detector (docs/INTERFACE.md),
so the app and the evaluation scripts can use either one.
"""

import re

DEFAULT_MODEL = "FacebookAI/roberta-large-mnli"
DEFAULT_THRESHOLD = 0.5
MIN_CLAUSE_WORDS = 4

# A clause ends at , ; : or before "but" / "because" / "although" / "while".
CLAUSE_BREAK = re.compile(
    r"[,;:]\s+|\s+(?=(?:but|because|although|while)\s)", re.IGNORECASE)
EDGE = " \t\n,;:.!?\"'“”‘’()"


def split_clauses(sentence):
    """
    Cut a sentence into clauses and return them as (start, end) character
    offsets. Each clause starts and ends on a word, and a clause with fewer
    than MIN_CLAUSE_WORDS words is joined to the one before it.
    """
    pieces = []
    position = 0
    for match in CLAUSE_BREAK.finditer(sentence):
        pieces.append((position, match.start()))
        position = match.end()
    pieces.append((position, len(sentence)))

    clauses = []
    for start, end in pieces:
        # Move the borders inwards past spaces and punctuation.
        while start < end and sentence[start] in EDGE:
            start += 1
        while end > start and sentence[end - 1] in EDGE:
            end -= 1
        if start >= end:
            continue
        if clauses and len(sentence[start:end].split()) < MIN_CLAUSE_WORDS:
            clauses[-1] = (clauses[-1][0], end)
        else:
            clauses.append((start, end))
    # A short first clause is joined to the second one.
    if len(clauses) > 1 and len(sentence[clauses[0][0]:clauses[0][1]].split()) < MIN_CLAUSE_WORDS:
        clauses[1] = (clauses[0][0], clauses[1][1])
        clauses.pop(0)
    return clauses


class Detector:
    def __init__(self, model_path=None, device="cpu", threshold=None, scorer=None):
        """
        model_path: Hugging Face id or local folder of an NLI model.
        device: "cuda", "mps" or "cpu".
        threshold: unsupported score above which a sentence is flagged.
        scorer: optional function for tests. It takes a list of
            (premise, hypothesis) pairs and returns P(entailment) for each.
        """
        self.threshold = DEFAULT_THRESHOLD if threshold is None else threshold
        if scorer is not None:
            self.scorer = scorer
            return

        # Imported here so that tests with a fake scorer do not need torch.
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = model_path or DEFAULT_MODEL
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name)
        self.model.to(device).eval()
        if str(device).startswith("cuda"):
            # Half precision uses the tensor cores of the GPU and makes each
            # call several times faster; the scores change only slightly.
            self.model.half()
        # The position of the entailment class differs between NLI models.
        labels = {index: label.lower() for index, label in self.model.config.id2label.items()}
        matches = [index for index, label in labels.items() if "entail" in label]
        if not matches:
            raise ValueError(f"{name} has no entailment label: {labels}")
        self.entailment = int(matches[0])
        self.scorer = self.model_scores

    def model_scores(self, pairs):
        """P(entailment) for each (premise, hypothesis) pair, in one batch."""
        batch = self.tokenizer(
            [premise for premise, _ in pairs], [hypothesis for _, hypothesis in pairs],
            truncation="only_first",   # if too long, cut the segment, not the sentence
            max_length=512, padding=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            logits = self.model(**batch).logits
        probabilities = self.torch.softmax(logits.float(), dim=-1)[:, self.entailment]
        return [float(p) for p in probabilities.cpu()]

    def unsupported(self, texts, evidence):
        """
        Unsupported score of each text against all evidence segments:
        1 - max P(entailment). All pairs are scored in one batch.
        """
        pairs = [(segment, text) for text in texts for segment in evidence]
        scores = self.scorer(pairs)
        n = len(evidence)
        return [1.0 - max(scores[i * n:(i + 1) * n]) for i in range(len(texts))]

    def detect(self, sentence, evidence, threshold=None):
        """
        Check one generated sentence against the retrieved evidence.
        Returns a dict with "supported", "sentence_score" and "spans"
        (see docs/INTERFACE.md).
        """
        if threshold is None:
            threshold = self.threshold
        if not sentence.strip():
            return {"supported": True, "sentence_score": 0.0, "spans": []}

        stripped = sentence.strip()
        first = sentence.index(stripped)
        whole = (first, first + len(stripped))
        if not evidence:
            span = {"start": whole[0], "end": whole[1], "score": 1.0}
            return {"supported": False, "sentence_score": 1.0, "spans": [span]}

        sentence_score = round(self.unsupported([stripped], evidence)[0], 3)
        if sentence_score < threshold:
            return {"supported": True, "sentence_score": sentence_score, "spans": []}

        clauses = split_clauses(sentence)
        if len(clauses) < 2:
            span = {"start": whole[0], "end": whole[1], "score": sentence_score}
            return {"supported": False, "sentence_score": sentence_score, "spans": [span]}

        # The sentence as a whole is unsupported; find the clauses to blame.
        scores = self.unsupported([sentence[start:end] for start, end in clauses], evidence)
        flagged = [(clause, score) for clause, score in zip(clauses, scores)
                   if score >= threshold]
        if flagged:
            spans = [{"start": start, "end": end, "score": round(score, 3)}
                     for (start, end), score in flagged]
        else:
            # Every clause passes alone but the sentence does not: blame the
            # weakest clause and report the sentence score for it.
            (start, end), _ = max(zip(clauses, scores), key=lambda item: item[1])
            spans = [{"start": start, "end": end, "score": sentence_score}]
        return {"supported": False, "sentence_score": sentence_score, "spans": spans}
