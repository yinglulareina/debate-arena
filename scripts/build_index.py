"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Step 3 of the data pipeline: embed the segments and store them in Chroma.

    python scripts/build_index.py            # add new segments
    python scripts/build_index.py --rebuild  # delete the database first

Embedding happens once, offline. At serving time only the query is embedded.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402
from app.embed import SentenceEmbedder  # noqa: E402
from app.index import SegmentIndex  # noqa: E402
from app.schema import Segment  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="delete the existing database before indexing")
    args = parser.parse_args()

    settings = load_settings()
    path = settings.data_dir / "segments.jsonl"
    if not path.exists():
        sys.exit(f"{path} not found. Run scripts/build_segments.py first.")
    with open(path, encoding="utf-8") as f:
        segments = [Segment.from_dict(json.loads(line)) for line in f if line.strip()]

    if args.rebuild and settings.chroma_dir.exists():
        shutil.rmtree(settings.chroma_dir)

    index = SegmentIndex(settings.chroma_dir, SentenceEmbedder(settings.embed_model))
    start = time.perf_counter()
    index.add(segments, progress=True)
    seconds = time.perf_counter() - start

    print(f"Indexed {len(segments)} segments in {seconds:.0f} s")
    for speaker, n in index.counts().items():
        print(f"  {speaker:10s} {n:7d}")
    print(f"  total      {index.count():7d}")


if __name__ == "__main__":
    main()
