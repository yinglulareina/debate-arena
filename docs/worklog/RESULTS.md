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
