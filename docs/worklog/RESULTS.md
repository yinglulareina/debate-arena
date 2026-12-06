# Results

## 2026-11-27: first version of the app side

### What exists
- Data pipeline (`scripts/fetch_data.py`, `build_segments.py`,
  `build_index.py`), parsers and segmenter (`app/ingest/`).
- Retrieval, generation, debate loop, server (`app/`).
- React frontend (`frontend/`).
- Dockerfile and compose files.

### What was verified
| Check | Result |
|---|---|
| Unit tests + detector contract tests (`pytest`) | 39 passed, 1 skipped (speed test needs a limit) |
| Python 3.13 with the pinned versions of chromadb, fastapi, sse-starlette | Tests run in this environment |
| Frontend build (`npm run build`) | OK, about 154 kB JavaScript |
| Full UI flow in sample mode (4 questions, 8 turns, 20 sentences) | All sentences received a verdict, citations open the source panel, no browser errors |

### What was not verified yet
| Item | Why |
|---|---|
| Real data download and parsing | Needs to run on a machine with open internet access |
| Embedding model and Ollama | Same |
| Docker build, GCP deployment | Not run yet |
| Trained detector | In progress on the detector side; the stub is used |

### Commands for the first real run
```bash
cd debate-arena
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt
pytest                                   # expect 39 passed, 1 skipped
python scripts/fetch_data.py             # downloads into data/raw/
python scripts/build_segments.py         # prints counts; note them below
python scripts/build_index.py --rebuild
ollama pull llama3.1:8b
cd frontend && npm install && npm run build && cd ..
uvicorn app.server:app --port 8000       # open http://localhost:8000
```

### Numbers to fill in after the first real run
| Item | Value |
|---|---|
| Transcript turns per speaker label | |
| Segments: musk podcast / musk tweet / lecun podcast | |
| Total entries (required: 10,000) | |
| Indexing time | |
| Time to first sentence | |
| Seconds per sentence (LLM) | |

## 2026-11-29: first run on real data

| Item | Value |
|---|---|
| LeCun, Lex Fridman #416 | 394 turns, 173 segments |
| Musk, Lex Fridman #400 | 549 turns, 147 segments |
| Musk, Lex Fridman #438 | 1772 turns (7 speaker labels), 91 segments |
| Musk posts | 60,567 rows, 16,994 kept (43,356 too short, duplicates removed) |
| Posts with a direct link / search link | 2,668 / 14,326 |
| Total entries | 17,405 (required: 10,000) |
| Entries per speaker | Musk 17,232, LeCun 173 |

The data is very uneven between the two speakers (see P2), and only about
520 of Musk's posts mention AI by keyword.

## 2026-11-29: all official transcripts

| Item | Value |
|---|---|
| Transcript pages downloaded | 125 (all parsed, none empty) |
| Database entries | 29,956 (required: 10,000) |
| Words | 2.87 million, about 96 per entry |
| Speakers | 143, of which 139 have at least 40 entries |
| Entries with a chapter title | all but one |
| Entries with a direct link to the video second | all |
| Elon Musk / Yann LeCun | 238 (2 episodes) / 173 (1 episode) |
| Other AI guests | Dario Amodei 224, Demis Hassabis 165, Jensen Huang 164, Sam Altman 140, Sundar Pichai 126, Marc Andreessen 317 |

Four labels are not real speakers ("Michael", "Andrew", "Interviewer",
"MUSIC"); they have fewer than 40 entries and are not offered in the UI.

## 2026-11-29: first debate with the real LLM (llama3.1:8b on the laptop)

The whole chain works: retrieval, generation by Ollama, sentence splitting,
citations, embedded video at the cited second. The detector is still the
stub, so the highlights are random.

Observed problems and what we changed:

| Problem | Change |
|---|---|
| Some turns had 10 sentences because the model copied whole excerpts | Token limit lowered to 170, at most 5 sentences per turn, stricter prompt |
| The last sentence of a long turn was cut in the middle | A rest without end punctuation is dropped |
| The model copied 2-3 sentences and cited only after the last one | Earlier uncited sentences receive the citation of the next cited sentence |
| Suggested topics matched unrelated chapters ("Merging with AI" with "Llama 3") and named people | Matching now uses title similarity plus centered content similarity; the prompt forbids names |

## 2026-12-03: Docker and first latency numbers

- `docker compose build` works (about 5 minutes). The app container runs on
  the laptop with the natively running Ollama
  (`OLLAMA_URL=http://host.docker.internal:11434`), reads the mounted
  `data/` folder (139 speakers offered) and completes a debate.
- Latency on the laptop (Apple M5, llama3.1:8b, strict mode, 3 questions):
  6 turns and 24 sentences in 24.9 s, first sentence after 3.0 s. The
  proposal target is 30 s for 6 turns. Detector time is not meaningful yet
  (stub). Still to measure on the GCP GPU.

## 2026-12-04: GCP deployment and first detector evaluation

Deployment: GCP VM in us-west1-a, n1-standard-4 with one NVIDIA T4 (16 GB),
Deep Learning VM image (Ubuntu 24.04, driver 580, CUDA 13). L4 machines
(G2) could not be created because the G2 CPU quota of the new project is
still 0, and T4 capacity was free in only one of the US zones we tried.
The data was rebuilt on the VM from scratch with the scripts in the README:
30,188 entries, 141 speakers (139 with at least 40 entries). This is a few
hundred more than on the laptop because new episodes were published since.

Latency on the T4 (llama3.1:8b, stub detector, 3 questions, demo pair):

| Run | Sentences | Whole debate | First sentence |
|---|---|---|---|
| 1 | 24 | 37.1 s | 1.9 s |
| 2 | 23 | 42.8 s | 0.8 s |

The T4 generates about 1.6 times slower than the laptop, so 6 turns do not
fit in 30 s. The demo debate now uses 2 questions (4 turns).

Detector evaluation on the first annotator's labels (170 sentences, 55 with
an unsupported span), `scripts/eval_detector.py` on the T4:

| Detector | Sentence P | Sentence R | Sentence F1 | Word F1 | Time per sentence |
|---|---|---|---|---|---|
| Stub (random baseline) | 0.322 | 0.345 | 0.333 | 0.097 | - |
| NLI baseline (roberta-large-mnli, threshold 0.5) | 0.746 | 0.800 | 0.772 | 0.647 | 385 ms mean, 244 ms median (fp32) |

By mode (NLI): rewrite F1 0.765 (n=90), strict F1 0.788 (n=80).
Threshold sweep (sentence F1 / word F1): best sentence F1 0.785 at 0.2,
best word F1 0.665 at 0.6; 0.5 is close to both (0.772 / 0.647) and stays
the default. The NLI model is pretrained and was not trained by us. The
numbers use one annotator only; agreement needs the second annotator.

Change after this run: the NLI detector runs in half precision on CUDA,
to reduce the 385 ms per sentence. To be measured again.

## 2026-12-05: annotator agreement and the final test set

Both annotators labeled the same 170 sentences (`scripts/label.py`).
Agreement before discussion (`scripts/label_agreement.py ying yongxuan`):

| | Value |
|---|---|
| Sentence-level Cohen's kappa | 0.671 (raw agreement 85.9%) |
| Sentence-level kappa, strict mode | 0.754 |
| Sentence-level kappa, rewrite mode | 0.591 |
| Word-level F1 (ying as reference) | 0.675 |

Of the 55 sentences labeled differently, 31 differed only in span
boundaries, almost always because one annotator included stance phrases
("I think") or connecting words ("because") in the span. A boundary rule
was added to docs/LABELING.md and applied to these 31. The other 24 were
decided against all five evidence passages (eval/adjudication.md): 17 kept
as unsupported, 2 of them with a narrower span, and 7 judged supported.
The final test set eval/indomain_labeled.jsonl has 170 sentences, 58 of
them with an unsupported span.

## 2026-12-05: NLI baseline on the final test set

`scripts/eval_detector.py detector.detector_nli --device cuda` on the T4,
fp16, final test set (170 sentences, 58 unsupported), threshold 0.5:

| Subset | n | Sentence P | Sentence R | Sentence F1 | Word P | Word R | Word F1 |
|---|---|---|---|---|---|---|---|
| All | 170 | 0.797 | 0.810 | 0.803 | 0.534 | 0.774 | 0.632 |
| Rewrite | 90 | 0.805 | 0.786 | 0.795 | 0.513 | 0.765 | 0.614 |
| Strict | 80 | 0.778 | 0.875 | 0.824 | 0.581 | 0.792 | 0.671 |

Time per sentence: mean 71 ms, median 46 ms, max 273 ms. Half precision
made the detector about 5 times faster than fp32 (mean 385 ms before).

Threshold sweep (sentence F1 / word F1): 0.1 0.783/0.576, 0.2 0.812/0.596,
0.3 0.784/0.597, 0.4 0.810/0.614, 0.5 0.803/0.632, 0.6 0.779/0.625,
0.7 0.748/0.615, 0.8 0.733/0.627, 0.9 0.652/0.562. 0.5 has the best word
F1 and a sentence F1 close to the best, so it stays the default (it is also
the default of the slider in the UI).

Word-level precision (0.534) is the weak point: the detector marks whole
clauses, while the annotators mark only the unsupported words. The human
agreement before adjudication (word F1 0.675) gives a rough ceiling.

## 2026-12-05: latency with the real detector on the T4

Live site, NLI detector (fp16) and llama3.1:8b on the same T4, demo pair,
2 questions (4 speaker turns):

| Run | Sentences | Flagged | Whole debate | First sentence | Detector per sentence |
|---|---|---|---|---|---|
| 1 | 17 | 8 | 27.0 s | 1.8 s | 173 ms |
| 2 | 15 | 8 | 30.8 s | 1.2 s | 240 ms |

The detector is slower here than in the offline evaluation (71 ms) because
it shares the GPU with the LLM. The whole debate is at the 30 s target.

Problem found: with temperature 0 the LLM copied the field label of the
answer format, so suggested topics read "question: Should AI be
open-sourced?". The parser now removes such labels.

Change after these runs: at most 4 sentences per speaker turn (was 5) and a
token limit of 150 (was 170), the same limit the prompt already asks for.
Measured again on the live site, same pair and topic:

| Run | Sentences | Flagged | Whole debate | First sentence | Detector per sentence |
|---|---|---|---|---|---|
| 1 | 14 | 9 | 27.1 s | 0.9 s | 257 ms |
| 2 | 13 | 3 | 27.8 s | 1.3 s | 157 ms |
| 3 | 16 | 7 | 25.5 s | 1.0 s | 160 ms |

All three runs are under the 30 s target, with the first sentence after
about one second.

## 2026-12-05: detector trained on RAGTruth (run 1)

ModernBERT-base, token classification, 2 epochs on a Colab T4 (76 min),
learning rate 5e-5, effective batch 16, max length 1024. Data and labels as
in D26. Scripts: `scripts/train_detector.py`, `eval_ragtruth.py`,
`tune_threshold.py`; notebook `notebooks/train_detector.ipynb`.

### Training
| Epoch | Val loss | Val token F1 | Val sentence F1 |
|---|---|---|---|
| 1 | 0.151 | 0.515 | 0.506 |
| 2 (kept) | 0.158 | 0.549 | 0.552 |

### Threshold
Swept 0.05 to 0.95 on val. Both sentence F1 and token F1 are highest at
**0.2**; it is stored as `detector_threshold` in the model's `config.json`.
The model is cautious at 0.5 (precision well above recall), so a lower
threshold trades some precision for recall.

### RAGTruth test (8,346 sentences; 1,489 longer than 1024 tokens skipped)
| Threshold | Token P | Token R | Token F1 | Sentence P | Sentence R | Sentence F1 |
|---|---|---|---|---|---|---|
| 0.5 | 0.723 | 0.447 | 0.552 | 0.692 | 0.463 | 0.555 |
| 0.2 (tuned) | 0.633 | 0.535 | **0.580** | 0.582 | 0.543 | **0.562** |

Not directly comparable with published RAGTruth numbers: we score single
sentences, use only QA and Summary, and skip inputs over 1024 tokens.

### First look at in-domain text
On the contract-test example ("LeCun argues that LLMs lack a world model and
will reach AGI by 2030.") the added claim "will reach AGI by 2030" gets
0.97-0.99, but the supported part and the reporting phrase "LeCun argues
that" also get 0.5-0.85. RAGTruth has no speaker-attributed or first-person
sentences, so this shift is expected; step 7 measures it on the labelled
in-domain set.

## 2026-12-05: evidence modes (joined vs separate), see D28

Simulated app input on RAGTruth val (5,865 sentences, 491 with spans),
threshold 0.2, `scripts/compare_evidence_modes.py`; numbers saved in
`weights/detector-run1/evidence_modes_val.json`.

| Mode | Sentence P | Sentence R | Sentence F1 | Word P | Word R | Word F1 |
|---|---|---|---|---|---|---|
| joined (default) | 0.536 | 0.536 | **0.536** | 0.582 | 0.489 | **0.532** |
| separate | 0.346 | 0.680 | 0.459 | 0.374 | 0.613 | 0.465 |

Preliminary in-domain numbers (170 sentences, each annotator's labels
separately, before merging; post-hoc, not used for the choice):

| Mode | Sentence F1 (Ying / Yongxuan) | Word F1 (Ying / Yongxuan) |
|---|---|---|
| joined | 0.167 / 0.143 | - |
| separate | 0.617 / 0.571 | 0.485 / 0.430 |

The final numbers on `eval/indomain_labeled.jsonl` are in the section
"run 1 on the final test set" below.

Speed (contract-test example, 5 segments): joined CPU 104 ms, MPS 35 ms;
separate CPU 123 ms, MPS 36 ms.

## 2026-12-05: detector run 1 on the final test set

`scripts/eval_detector.py detector.detector --device mps`, final test set
(170 sentences, 58 unsupported), threshold 0.2 (tuned on RAGTruth val, not
changed). Numbers saved in `weights/detector-run1/indomain_*.json`.

| Detector | Subset | Sentence P | Sentence R | Sentence F1 | Word P | Word R | Word F1 |
|---|---|---|---|---|---|---|---|
| **run 1, joined (main result, D28)** | All | 1.000 | 0.086 | **0.159** | 0.875 | 0.031 | **0.061** |
| | Rewrite | 1.000 | 0.071 | 0.133 | 0.833 | 0.033 | 0.063 |
| | Strict | 1.000 | 0.125 | 0.222 | 1.000 | 0.028 | 0.055 |
| run 1, separate (post-hoc) | All | 0.923 | 0.414 | 0.571 | 0.681 | 0.304 | 0.421 |
| | Rewrite | 0.889 | 0.381 | 0.533 | 0.601 | 0.295 | 0.395 |
| | Strict | 1.000 | 0.500 | 0.667 | 0.920 | 0.325 | 0.481 |
| NLI baseline (above, threshold 0.5) | All | 0.797 | 0.810 | 0.803 | 0.534 | 0.774 | 0.632 |

Time per sentence on MPS: joined mean 28 ms, separate mean 35 ms.

Threshold sweep on this set (sentence F1 / word F1), for analysis only; the
threshold stays 0.2:

| Threshold | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|
| joined | 0.294 / 0.136 | 0.159 / 0.061 | 0.129 / 0.044 | 0.067 / 0.032 | 0.067 / 0.012 | 0.000 / 0.000 |
| separate | 0.607 / 0.463 | 0.571 / 0.421 | 0.481 / 0.397 | 0.405 / 0.329 | 0.294 / 0.232 | 0.129 / 0.107 |

Run 1 transfers poorly: what it flags is almost always right (precision
0.92-1.00), but with joined evidence it finds only 5 of 58 unsupported
sentences. Even the post-hoc separate mode stays far below the NLI
baseline. A lower threshold would not fix it (0.294 at 0.1). The detector
in the app is therefore the NLI baseline; run 2 (D29) tests whether
app-like training data closes part of the gap.


## 2026-12-05: detector run 2 (augmented training data, D29)

Same model and settings as run 1, trained on `data/ragtruth_aug`
(`notebooks/train_detector_run2.ipynb`, Colab T4, 87 min). Best epoch
chosen on the augmented val set.

### Training
| Epoch | Val loss | Val token F1 | Val sentence F1 |
|---|---|---|---|
| 1 | 0.148 | 0.453 | 0.444 |
| 2 (kept) | 0.153 | 0.552 | 0.542 |

Threshold tuned on the augmented val set: **0.15** (sentence F1 0.570),
stored in `config.json`.

### RAGTruth test (original, unchanged; 8,346 sentences)
| Model | Threshold | Token F1 | Sentence P | Sentence R | Sentence F1 |
|---|---|---|---|---|---|
| run 1 | 0.5 | 0.552 | 0.692 | 0.463 | 0.555 |
| run 2 | 0.5 | 0.564 | 0.713 | 0.472 | 0.568 |
| run 1 | 0.2 (own) | 0.580 | 0.582 | 0.543 | 0.562 |
| run 2 | 0.15 (own) | 0.589 | 0.526 | 0.600 | 0.560 |

The augmentation did not hurt the original format.

### Selection on simulated app input (RAGTruth val, D28/D29 rule)
| Model | Mode | Sentence P | Sentence R | Sentence F1 | Word F1 |
|---|---|---|---|---|---|
| run 1 | joined | 0.536 | 0.536 | 0.536 | 0.532 |
| run 2 | joined | 0.497 | 0.587 | **0.538** | **0.551** |
| run 1 | separate | 0.346 | 0.680 | 0.459 | 0.465 |
| run 2 | separate | 0.371 | 0.648 | 0.472 | 0.512 |

Run 2 passes the rule (0.538 > 0.536), by a very small margin; recorded in
D29 before the in-domain run.

### Final in-domain test set (170 sentences, 58 unsupported)
Each model at its own threshold; numbers in `weights/detector-run*/indomain_*.json`.

| Detector | Sentence P | Sentence R | Sentence F1 | Word P | Word R | Word F1 |
|---|---|---|---|---|---|---|
| run 1, joined | 1.000 | 0.086 | 0.159 | 0.875 | 0.031 | 0.061 |
| **run 2, joined (main result)** | 1.000 | 0.155 | **0.269** | 0.975 | 0.117 | **0.209** |
| run 1, separate (post-hoc) | 0.923 | 0.414 | 0.571 | 0.681 | 0.304 | 0.421 |
| run 2, separate (post-hoc) | 0.941 | 0.276 | 0.427 | 0.776 | 0.187 | 0.302 |
| NLI baseline (threshold 0.5) | 0.797 | 0.810 | 0.803 | 0.534 | 0.774 | 0.632 |

Run 2 by subset (joined): rewrite sentence F1 0.250 / word F1 0.225,
strict 0.316 / 0.172. Time per sentence on MPS: 29 ms joined, 34 ms
separate.

Threshold sweep, run 2 joined (sentence F1 / word F1), analysis only:
0.1 0.389/0.275, 0.2 0.242/0.170, 0.3 0.159/0.144, 0.5 0.159/0.083,
0.7 0.000/0.000.

Reading: the app-like training data helps where it was aimed. In joined
mode run 2 finds 9 of 58 unsupported sentences instead of 5, and word F1
rises from 0.061 to 0.209, still with almost no false alarms. It does not
close the gap: recall stays low and the NLI baseline is far ahead. Run 2 is
worse than run 1 in separate mode, which fits its training (half of it saw
several segments in one input). The remaining gap is probably the spoken,
first-person style and same-speaker evidence that RAGTruth cannot imitate;
in-domain training data would be the next step.
