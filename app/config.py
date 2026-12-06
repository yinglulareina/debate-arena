"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Settings for the app. Every value can be changed with an environment
variable, so the same code runs on a laptop, in Docker and on GCP.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path            # raw downloads and segments.jsonl
    chroma_dir: Path          # persistent vector database
    sources_file: Path        # list of speakers and data sources
    embed_model: str          # sentence-transformers model name
    ollama_host: str          # URL of the local Ollama server
    llm_model: str            # model tag served by Ollama
    detector_module: str      # Python module that provides Detector
    detector_model: str       # path or hub id of the detector weights
    detector_device: str      # "cuda", "mps" or "cpu"
    detector_threshold: float  # lowest score that is sent to the UI
    detector_alt_module: str  # optional second detector the UI can switch to
    detector_alt_model: str   # its weights
    top_k: int                # segments retrieved per turn
    min_similarity: float     # below this the speaker abstains
    min_speaker_entries: int  # speakers with fewer segments are not offered
    fake: bool                # run with built-in sample data and no models


def load_settings():
    """Read settings from environment variables with sensible defaults."""
    env = os.environ.get
    data_dir = Path(env("DATA_DIR", ROOT / "data"))
    return Settings(
        data_dir=data_dir,
        chroma_dir=Path(env("CHROMA_DIR", data_dir / "chroma")),
        sources_file=Path(env("SOURCES_FILE", ROOT / "config" / "sources.json")),
        embed_model=env("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        ollama_host=env("OLLAMA_HOST", "http://localhost:11434"),
        llm_model=env("LLM_MODEL", "llama3.1:8b"),
        detector_module=env("DETECTOR_MODULE", "detector.detector_stub"),
        detector_model=env("DETECTOR_MODEL", ""),
        detector_device=env("DETECTOR_DEVICE", "cpu"),
        detector_threshold=float(env("DETECTOR_THRESHOLD", "0.3")),
        detector_alt_module=env("DETECTOR_ALT_MODULE", ""),
        detector_alt_model=env("DETECTOR_ALT_MODEL", ""),
        top_k=int(env("TOP_K", "5")),
        min_similarity=float(env("MIN_SIMILARITY", "0.30")),
        min_speaker_entries=int(env("MIN_SPEAKER_ENTRIES", "40")),
        fake=env("DEBATE_FAKE", "0") == "1",
    )


def load_sources(path):
    """Load the JSON file that lists speakers and where their data comes from."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
