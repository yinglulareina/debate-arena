# Goals

Status of the app side (data, retrieval, generation, UI, deployment).
Updated 2026-11-27.

| # | Goal | Done when | Status |
|---|---|---|---|
| G1 | Data ingestion and segmenting | Scripts download the podcast transcripts and the post dataset and produce segments with speaker, time and source link | Code and tests done. Not yet run on real data |
| G2 | Index | Segments are embedded and stored in Chroma, one collection per speaker; a script reports whether we reach 10k entries | Code and tests done. Not yet run on real data |
| G3 | Retrieval | Per-speaker search, abstain below a similarity threshold, no segment used twice | Done, tested |
| G4 | Generation | Local Ollama model streams a turn; sentences are cut and their citations parsed; strict and rewrite modes | Done, tested with a scripted LLM. Not yet run with Ollama |
| G5 | Debate loop | Moderator, follow-up questions, second speaker retrieved with the first speaker's statement | Done, tested |
| G6 | Server | FastAPI with a Server-Sent Events stream; verdicts arrive after sentences | Done, tested |
| G7 | Frontend | React page: sentences appear grey, turn black when checked, flagged text highlighted, clickable citations, embedded video, sensitivity slider | Done, checked in sample mode with screenshots |
| G8 | Containers and deployment | Dockerfile, compose files, README | Files written. Docker build not yet run |
| G9 | Worklog | Goals, decisions, problems, results in `docs/worklog/` | This folder |

## Next steps, in order

Updated 2026-11-29. Done since the first version: real data pipeline
(29,956 entries from 125 transcripts), first debates with the local LLM,
topic suggestions, sample export script.

1. Export samples (`scripts/export_samples.py`) and hand `eval/samples.jsonl`
   to the detector side; label 150-200 sentences together (see D20).
2. Docker build on the laptop, then GCP deployment (target: Dec 4-5).
3. Plug in the trained detector (`DETECTOR_MODULE=detector.detector`).
4. Fix the demo pair and topic; rehearse; record a backup video.
5. Retrieval evaluation (Recall@k) and latency table for the report
   (`data/latency.jsonl` collects the numbers; target: 6 turns in 30 s on
   the GPU machine).
