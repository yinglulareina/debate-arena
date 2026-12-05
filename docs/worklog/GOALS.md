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

Updated 2026-12-03 (demo: Dec 7).

1. Docker build on the laptop; GCP VM with GPU; run the demo there.
2. Label the 170 sentences (both of us), agreement, final test set.
3. Evaluate the NLI baseline now; evaluate the trained detector when it
   arrives and plug it in (`DETECTOR_MODULE=detector.detector`).
4. Measure latency on the GPU machine (target: 6 turns in 30 s).
5. Fix the demo pair and topic; rehearse; record a backup video.
6. Report, system diagram, slides.
