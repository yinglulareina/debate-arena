# Detector Interface

This file is the contract between the app (Ying) and the hallucination
detector (Yongxuan). The app only depends on what is written here. Anything
inside the detector (tokenizer, model, how the input is built) can change
freely as long as this contract still holds.

## 1. How the app uses it

```python
from detector.detector import Detector

# Created once when the server starts. Loading weights is slow, so it must
# not happen inside detect().
detector = Detector(model_path="path-or-hub-id", device="cuda")

result = detector.detect(
    sentence="LeCun argues that LLMs lack a world model and will reach AGI by 2030.",
    evidence=[
        "current LLMs don't have a world model, they can't really plan ...",
        "I don't think scaling up LLMs is going to get us to human-level AI ...",
    ],
)
```

## 2. Class signature

```python
class Detector:
    def __init__(self, model_path: str, device: str = "cpu",
                 threshold: float | None = None): ...

    def detect(self, sentence: str, evidence: list[str],
               threshold: float | None = None) -> dict: ...
```

| Argument | Meaning |
|---|---|
| `model_path` | Local folder or Hugging Face Hub id of the fine-tuned model. |
| `device` | `"cuda"` (GCP, Colab), `"mps"` (Mac), or `"cpu"`. |
| `threshold` | Probability above which a token counts as unsupported. `None` means "use the default tuned on the validation set". The default is stored with the model, so the app never needs to know its value. |
| `sentence` | One generated sentence (English, about 15-40 words). It may start with the speaker name, e.g. "Musk says ...". |
| `evidence` | Plain text of the retrieved segments, most relevant first. All items come from the same speaker. No metadata, no speaker tags. |

## 3. Return value

```python
{
    "supported": False,
    "sentence_score": 0.95,
    "spans": [
        {"start": 46, "end": 68, "score": 0.95}
    ]
}
```

| Field | Meaning |
|---|---|
| `supported` | `True` if no span is returned. Always equal to `len(spans) == 0`. |
| `sentence_score` | Highest unsupported probability over all tokens of the sentence, in [0, 1]. Returned even when `supported` is `True`. |
| `spans` | Unsupported parts of the sentence. Empty list if everything is supported. |
| `start`, `end` | **Character** offsets into `sentence`, Python slice style (`end` is exclusive). In the example, `sentence[46:68] == "will reach AGI by 2030"`. |
| `score` | Highest token probability inside the span, in [threshold, 1]. |

Rules for `spans`:

1. Offsets are characters, not tokens. The detector converts token positions
   back to character positions before returning.
2. `0 <= start < end <= len(sentence)`.
3. Spans are sorted by `start` and do not overlap.
4. A span starts and ends on word boundaries (no half words) and has no
   leading or trailing whitespace.
5. Neighbouring unsupported tokens are merged into one span.

## 4. Token alignment

The model works on subword tokens, the app works on characters, and the
labels are given per word. Spoken transcripts make this harder than news
text: contractions ("don't", "it's"), curly quotes, numbers and filler words
are split into several tokens, and there is little punctuation.

- Use the tokenizer's offset mapping (`return_offsets_mapping=True`) to go
  from tokens to character positions. Do not rebuild positions by searching
  for token text in the sentence.
- Training: a word gets label 1 if the annotated span overlaps it. All
  subword tokens of the word get the word's label (or only the first one,
  with the others ignored in the loss; either is fine, but use the same rule
  for training and prediction).
- Prediction: a word is unsupported if any of its tokens is above the
  threshold. The returned span covers whole words (rule 4 above).
- `tests/test_contract.py` checks that spans start and end on word
  boundaries. Please also run the model on `eval/samples.jsonl` and look at a
  few highlighted spans by eye before hand-over.

## 5. Corner cases

| Input | Expected result |
|---|---|
| `evidence == []` | Whole sentence is one span with score 1.0, `supported` is `False`. |
| `sentence` empty or only whitespace | `supported` is `True`, `spans` is `[]`, `sentence_score` is 0.0. |
| Evidence longer than the model limit | Drop evidence from the end of the list (least relevant first). Never cut the sentence. |
| Same input twice | Same output (model in eval mode, no randomness). |

`detect()` should not raise on normal text input.

## 6. Input size and speed

| Item | Value |
|---|---|
| Sentence length | about 30 tokens, at most 64 |
| Evidence | up to 5 items |
| Podcast segment | at most 170 words (about one minute of speech), mean 96 words |
| Typical total input | about 750 tokens (measured on 46 real samples: evidence 390-650 words, sentence 5-58 words) |
| Speed on GPU (T4) | at most 200 ms per call |
| Speed on CPU | at most 1.5 s per call |

Evidence text is spoken language: long sentences, filler words, little
punctuation. This is different from the news text in RAGTruth, so please test
with `eval/samples.jsonl` (real sentences with their evidence, written by
`scripts/export_samples.py`).

## 7. Delivery

| Item | Detail |
|---|---|
| Code | `detector/detector.py` with the `Detector` class above |
| Weights | Hugging Face Hub (private repo) |
| Before each hand-over | `DETECTOR_MODULE=detector.detector pytest tests/test_contract.py` passes |
| Stub | `detector/detector_stub.py` has the same interface and is used until the real model is ready |

| Date | Milestone |
|---|---|
| now | Stub in use |
| Dec 1 | First trained version |
| Dec 3 | Final version with tuned threshold |
| Dec 7 | Demo |
