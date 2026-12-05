# Debate Arena

CS 6120 Final Project. Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx).

Pick two podcast guests and a topic. The app builds a live, moderated debate
from what each person actually said on the Lex Fridman Podcast. Every sentence
links to its source (the video at the exact second, or the post), and every
sentence is checked by a hallucination detector that we trained ourselves.

## How it works

```
question ─► retrieve the speaker's own segments (Chroma, one collection per speaker)
         ─► local LLM (Ollama) condenses them into 2-4 cited sentences
         ─► each sentence is shown at once (grey)
         ─► detector checks the sentence against the segments
         ─► sentence turns black, unsupported words are highlighted
```

The second speaker is retrieved with the first speaker's statement as the
query, so the answer responds to it. A moderator (generated, clearly
labeled, not checked) asks the questions and hands over.

## Repository layout

| Path | Content |
|---|---|
| `app/ingest/` | Parsers: podcast transcripts, captions, posts; segmenting |
| `app/index.py`, `app/embed.py` | Embeddings and the Chroma index |
| `app/debate.py` | Debate loop: retrieve, generate, check, emit events |
| `app/topics.py` | Topic suggestions for a pair of speakers |
| `app/llm.py`, `app/prompts.py` | Ollama client and prompts |
| `app/server.py` | FastAPI server with a Server-Sent Events stream |
| `detector/` | Hallucination detectors behind one interface (`docs/INTERFACE.md`): stub, pretrained NLI baseline, trained model |
| `eval/` | Real detector inputs, human labels and the labeled test set |
| `frontend/` | React page |
| `scripts/` | Data pipeline (fetch, build segments, build index), sample export, labeling page, agreement and detector evaluation |
| `config/sources.json` | Speakers and data sources |
| `tests/` | Unit tests and detector contract tests |
| `docs/worklog/` | Goals, decisions, problems and results |

## Quick look without any model (sample mode)

Sample mode uses invented speakers, a scripted text generator and the stub
detector. It needs no downloads and shows the full UI flow.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt
cd frontend && npm install && npm run build && cd ..
DEBATE_FAKE=1 uvicorn app.server:app --port 8000
# open http://localhost:8000
```

## Full setup on one machine

Requirements: Python 3.13, Node 20+, [Ollama](https://ollama.com).

```bash
# 1. Python environment
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements-app.txt

# 2. Data: download, segment, index (about 15 minutes)
python scripts/fetch_data.py         # all official transcripts, about 125 pages
python scripts/build_segments.py     # prints speakers and the number of entries
python scripts/build_index.py --rebuild

# 3. Local LLM
ollama pull llama3.1:8b

# 4. Frontend
cd frontend && npm install && npm run build && cd ..

# 5. Run
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000.

## Run with Docker

```bash
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1:8b
# on a machine with an NVIDIA GPU:
# docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

On a Mac, Docker cannot use the GPU. Run Ollama natively and start only the
app container:

```bash
OLLAMA_URL=http://host.docker.internal:11434 docker compose up -d --no-deps app
```

The `data/` folder (segments and the vector database) is mounted into the
container, so build it first with the scripts above, or run them inside the
container: `docker compose exec app python scripts/fetch_data.py` and so on.

## Settings

All settings are environment variables (see `app/config.py`).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `llama3.1:8b` | Model tag served by Ollama |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `DETECTOR_MODULE` | `detector.detector_stub` | `detector.detector` = trained model, `detector.detector_nli` = pretrained NLI baseline |
| `DETECTOR_MODEL` | empty | Path or hub id of the detector weights |
| `DETECTOR_DEVICE` | `cpu` | `cuda`, `mps` or `cpu` |
| `MIN_SIMILARITY` | `0.30` | Below this a speaker abstains |
| `MIN_SPEAKER_ENTRIES` | `40` | Speakers with fewer entries are not offered |
| `MIN_TOPIC_SUPPORT` | `0.35` | Suggested topics need this much material on both sides |
| `DEBATE_FAKE` | `0` | `1` = sample mode |

## Tests

```bash
pytest                       # unit tests + contract tests against the stub
DETECTOR_MODULE=detector.detector DETECTOR_MODEL=<path> pytest tests/test_contract.py
```

## Data sources

- Lex Fridman Podcast, official transcripts (lexfridman.com). Every episode
  with a transcript is used. The transcripts have speaker labels and
  timestamps that link to the YouTube video, so each database entry can be
  cited at the exact second. Each guest becomes a speaker.
- Optional: single-speaker talks on YouTube (captions) and posts on X, see
  `config/sources.json` and `scripts/build_segments.py --with-posts`.
- Detector training data: RAGTruth (Niu et al., 2024).

The raw data is not stored in this repository; `scripts/fetch_data.py`
downloads it.

Speaker portraits are the YouTube thumbnails of the cited episodes. They are
loaded from YouTube by the page and are not stored here. They belong to
their owners and are used only to identify the speaker in this course
project.
