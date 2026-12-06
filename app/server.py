"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

HTTP server. Run with:

    uvicorn app.server:app --host 0.0.0.0 --port 8000

Endpoints:
  GET /api/config   speakers, preset topics and model names for the UI
  GET /api/topics   topics that both chosen speakers talked about
  GET /api/debate   Server-Sent Events stream of one debate
  GET /api/health   quick check that the server is up
  GET /             the built React frontend (frontend/dist)

The models (embedder, LLM client, detector) are created once at start-up
and shared by all requests. A second detector can be loaded with
DETECTOR_ALT_MODULE; the UI then lets the user choose one per debate, so the
trained detector and the baseline can be compared live.
"""

import asyncio
import importlib
import json
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from app.config import ROOT, load_settings, load_sources
from app.debate import DebateEngine, DebateRequest
from app.embed import HashEmbedder, SentenceEmbedder
from app.index import SegmentIndex
from app.llm import FakeLLM, OllamaLLM
from app.schema import Segment
from app.topics import suggest_topics

MAX_ROUNDS = 12
MAX_TOPIC_CHARS = 200

# Names shown in the UI for the detector modules.
DETECTOR_LABELS = {
    "detector": "Ours: ModernBERT fine-tuned on RAGTruth",
    "detector_nli": "Baseline: pretrained NLI (RoBERTa-large-MNLI)",
    "detector_stub": "Stub: random scores, for testing",
}


def load_detectors(settings):
    """
    Load the main detector and, if configured, the second one.
    Returns a dict from key (the module name without "detector.") to
    {"label", "module", "detector"}, the main detector first.
    """
    wanted = [(settings.detector_module, settings.detector_model)]
    if settings.detector_alt_module and settings.detector_alt_module != settings.detector_module:
        wanted.append((settings.detector_alt_module, settings.detector_alt_model))
    detectors = {}
    for module, model in wanted:
        detector_class = importlib.import_module(module).Detector
        key = module.rsplit(".", 1)[-1]
        detectors[key] = {
            "label": DETECTOR_LABELS.get(key, key),
            "module": module,
            "detector": detector_class(model_path=model or None, device=settings.detector_device),
        }
    return detectors


def build_components(settings):
    """Create the index, LLM, detectors and speaker list."""
    detectors = load_detectors(settings)
    detector = next(iter(detectors.values()))["detector"]

    if settings.fake:
        # Sample mode: invented speakers, no model downloads, no Ollama.
        with open(ROOT / "config" / "sample_data.json", encoding="utf-8") as f:
            sample = json.load(f)
        index = SegmentIndex(None, HashEmbedder())
        index.add([Segment.from_dict(s) for s in sample["segments"]])
        return {
            "index": index,
            "llm": FakeLLM(delay=0.04),
            "detector": detector,
            "detectors": detectors,
            "names": {k: v["name"] for k, v in sample["speakers"].items()},
            "portraits": {},
            "topics": sample["preset_topics"],
            "min_similarity": 0.05,   # hash embeddings give low similarities
            "min_topic_similarity": 0.3,
            "min_topic_support": 0.0,
            "min_entries": 1,
            "default_pair": [],
            "demo": sample.get("demo"),
            "llm_model": "sample text (no model)",
        }

    sources = load_sources(settings.sources_file)
    # speakers.json is written by scripts/build_segments.py.
    with open(settings.data_dir / "speakers.json", encoding="utf-8") as f:
        speakers = json.load(f)
    index = SegmentIndex(settings.chroma_dir, SentenceEmbedder(settings.embed_model))
    return {
        "index": index,
        "llm": OllamaLLM(settings.ollama_host, settings.llm_model),
        "detector": detector,
        "detectors": detectors,
        "names": {key: info["name"] for key, info in speakers.items()},
        # YouTube video id whose thumbnail shows the speaker, or "".
        "portraits": {key: info.get("portrait", "") for key, info in speakers.items()},
        "topics": sources.get("preset_topics", []),
        "min_similarity": settings.min_similarity,
        "min_topic_similarity": 0.6,
        "min_topic_support": float(os.environ.get("MIN_TOPIC_SUPPORT", "0.35")),
        "min_entries": settings.min_speaker_entries,
        "default_pair": sources.get("default_pair", []),
        "demo": sources.get("demo"),
        "llm_model": settings.llm_model,
    }


def log_latency(settings, parts, request, end):
    """
    Append the timing numbers of one finished debate to data/latency.jsonl.
    The file is the raw data for the latency table in the report.
    """
    record = {
        "llm_model": parts["llm_model"],
        "detector": request.detector or settings.detector_module.rsplit(".", 1)[-1],
        "detector_device": settings.detector_device,
        "speakers": [request.speaker_a, request.speaker_b],
        "topic": request.topic,
        "mode": request.mode,
        **{key: value for key, value in end.items() if key not in ("type", "t")},
    }
    try:
        with open(settings.data_dir / "latency.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError as error:
        print(f"Could not write latency log: {error}")


def create_app(settings=None, components=None):
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app):
        parts = components or build_components(settings)
        app.state.parts = parts
        # The database does not change while the server runs, so the number
        # of segments per speaker is read once.
        app.state.counts = parts["index"].counts()
        app.state.topic_cache = {}   # (a, b) -> list of suggestions
        app.state.engine = DebateEngine(
            parts["index"], parts["llm"], parts["detector"], parts["names"],
            top_k=settings.top_k, min_similarity=parts["min_similarity"],
            detector_threshold=settings.detector_threshold,
            detectors={key: d["detector"] for key, d in parts.get("detectors", {}).items()})
        # Only one debate is generated at a time because there is one LLM.
        app.state.lock = threading.Lock()
        try:
            # Load the LLM into memory before the first user arrives.
            await asyncio.to_thread(parts["llm"].warm_up)
        except Exception as error:
            print(f"LLM warm-up failed: {error}")

        def prepare_default_topics():
            # Compute the topics of the default pair now, so the first
            # visitor sees them without waiting for the LLM.
            pair = parts["default_pair"]
            if len(pair) == 2 and all(app.state.counts.get(key) for key in pair):
                with app.state.lock:
                    app.state.topic_cache[tuple(pair)] = suggest_topics(
                        parts["index"], pair[0], pair[1], parts["names"],
                        llm=parts["llm"],
                        min_similarity=parts["min_topic_similarity"],
                        min_support=parts["min_topic_support"])

        threading.Thread(target=prepare_default_topics, daemon=True).start()
        yield

    app = FastAPI(title="Debate Arena", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config")
    def config(request: Request):
        parts = request.app.state.parts
        counts = request.app.state.counts
        # Offer only speakers with enough material for a few rounds.
        speakers = [{"key": key, "name": name, "entries": counts.get(key, 0),
                     "portrait": parts["portraits"].get(key, "")}
                    for key, name in sorted(parts["names"].items(), key=lambda kv: kv[1])
                    if counts.get(key, 0) >= parts["min_entries"]]
        # The one-click demo is offered only if both of its speakers exist.
        demo = parts.get("demo")
        if demo and not all(counts.get(demo.get(side)) for side in ("a", "b")):
            demo = None
        return {
            "speakers": speakers,
            "default_pair": parts["default_pair"],
            "demo": demo,
            "topics": parts["topics"],
            "modes": ["strict", "rewrite"],
            "entries": sum(counts.values()),
            "llm_model": parts["llm_model"],
            "detector": settings.detector_module.rsplit(".", 1)[-1],
            "detector_threshold": settings.detector_threshold,
            # One entry per loaded detector, the default first. "threshold"
            # is the detector's own recommended value (the slider starts
            # there); "lowest" is the lowest score it sends.
            "detectors": [
                {"key": key, "label": d["label"],
                 "threshold": getattr(d["detector"], "threshold", 0.5),
                 "lowest": min(settings.detector_threshold,
                               getattr(d["detector"], "threshold", 0.5))}
                for key, d in parts.get("detectors", {}).items()],
            "sample_mode": settings.fake,
        }

    @app.get("/api/topics")
    def topics(request: Request, a: str, b: str, threshold: float | None = None):
        """
        Topics that both speakers talked about, for the chosen pair.

        threshold is only for tuning: it overrides the minimum support and
        skips the cache, so the effect of a new value can be seen directly.
        """
        state = request.app.state
        parts = state.parts
        if a == b or not state.counts.get(a) or not state.counts.get(b):
            raise HTTPException(400, "Choose two different speakers that have data.")
        if threshold is not None:
            return {"topics": suggest_topics(parts["index"], a, b, parts["names"],
                                             llm=parts["llm"], limit=8,
                                             min_support=threshold)}
        if (a, b) not in state.topic_cache:
            # Use the LLM only if it becomes free soon; a running debate
            # must not be slowed down by this request.
            free = state.lock.acquire(timeout=10)
            try:
                suggestions = suggest_topics(
                    parts["index"], a, b, parts["names"],
                    llm=parts["llm"] if free else None,
                    min_similarity=parts["min_topic_similarity"],
                        min_support=parts["min_topic_support"])
            finally:
                if free:
                    state.lock.release()
            if not free:
                return {"topics": suggestions}   # not cached: titles only
            state.topic_cache[(a, b)] = suggestions
        return {"topics": state.topic_cache[(a, b)]}

    @app.get("/api/debate")
    async def debate(request: Request,
                     a: str, b: str,
                     topic: str = Query(min_length=3, max_length=MAX_TOPIC_CHARS),
                     mode: str = "strict",
                     rounds: int = Query(default=3, ge=1, le=MAX_ROUNDS),
                     detector: str = ""):
        parts = request.app.state.parts
        counts = request.app.state.counts
        if a == b or not counts.get(a) or not counts.get(b):
            raise HTTPException(400, "Choose two different speakers that have data.")
        if mode not in ("strict", "rewrite"):
            raise HTTPException(400, "mode must be 'strict' or 'rewrite'.")

        if detector and detector not in parts.get("detectors", {}):
            raise HTTPException(400, "Unknown detector.")
        debate_request = DebateRequest(a, b, topic.strip(), mode, rounds, detector)
        engine = request.app.state.engine
        lock = request.app.state.lock
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        stop = threading.Event()

        def emit(event):
            # Called from worker threads; hand the event to the event loop.
            if event and event["type"] == "debate_end" and not settings.fake:
                log_latency(settings, parts, debate_request, event)
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def work():
            try:
                with lock:
                    if not stop.is_set():
                        engine.run(debate_request, emit, stop.is_set)
            except Exception as error:
                emit({"type": "error", "message": str(error)})
            finally:
                emit(None)   # tells the stream below to finish

        threading.Thread(target=work, daemon=True).start()

        async def events():
            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield {"event": event["type"], "data": json.dumps(event)}
            finally:
                # The browser closed the page or the debate ended.
                stop.set()

        return EventSourceResponse(events())

    dist = ROOT / "frontend" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
