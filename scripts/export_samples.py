"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Export real detector inputs: generated sentences with their evidence.

    python scripts/export_samples.py
    python scripts/export_samples.py --pair sam-altman yann-lecun --topics 2

The script runs short debates with the real index and the local LLM (Ollama
must be running) and adds one record per generated sentence to
eval/samples.jsonl. Running it again adds to the file; use --overwrite to
start a new file. The records follow docs/LABELING.md; "spans" is empty
and is filled in during labeling. Both generation modes are used so that the
set contains close paraphrases and free rewrites.

Without --pair, the default pair from config/sources.json is used. Topics
are the ones the app would suggest for the pair, or the ones given with
--topic.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT, load_settings, load_sources  # noqa: E402
from app.debate import DebateEngine  # noqa: E402
from app.embed import SentenceEmbedder  # noqa: E402
from app.index import SegmentIndex  # noqa: E402
from app.llm import OllamaLLM  # noqa: E402
from app.samples import collect_samples, make_requests  # noqa: E402
from app.topics import suggest_topics  # noqa: E402
from detector.detector_stub import Detector  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"),
                        help="speaker keys; can be given several times")
    parser.add_argument("--topic", action="append",
                        help="debate topic; can be given several times")
    parser.add_argument("--topics", type=int, default=3,
                        help="number of suggested topics per pair (default 3)")
    parser.add_argument("--rounds", type=int, default=2,
                        help="moderator questions per debate (default 2)")
    parser.add_argument("--out", default=str(ROOT / "eval" / "samples.jsonl"))
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file instead of adding to it")
    args = parser.parse_args()

    settings = load_settings()
    sources = load_sources(settings.sources_file)
    with open(settings.data_dir / "speakers.json", encoding="utf-8") as f:
        names = {key: info["name"] for key, info in json.load(f).items()}

    index = SegmentIndex(settings.chroma_dir, SentenceEmbedder(settings.embed_model))
    llm = OllamaLLM(settings.ollama_host, settings.llm_model)
    # The verdicts are not exported, so the stub detector is enough here.
    engine = DebateEngine(index, llm, Detector(delay=0), names,
                          top_k=settings.top_k, min_similarity=settings.min_similarity)

    pairs = args.pair or [sources["default_pair"]]
    plan = []
    for a, b in pairs:
        for key in (a, b):
            if key not in names:
                sys.exit(f"Unknown speaker key: {key} (see data/speakers.json)")
        topics = args.topic
        if not topics:
            suggested = suggest_topics(index, a, b, names, llm=llm, min_support=0.35)
            topics = [item["topic"] for item in suggested[:args.topics]]
            print(f"Topics for {a} / {b}: {topics}")
        plan.extend((a, b, topic) for topic in topics)
    if not plan:
        sys.exit("No topics found. Give one with --topic.")

    out = Path(args.out)
    existing = []
    if out.exists() and not args.overwrite:
        with open(out, encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]
        print(f"{out.name} has {len(existing)} sentences; new ones are added.")

    requests = make_requests(plan, rounds=args.rounds)
    print(f"Running {len(requests)} debates ...")
    new = collect_samples(engine, requests, progress=print, existing=existing)
    records = existing + new

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    by_speaker = Counter(r["speaker"] for r in records)
    by_mode = Counter(r["mode"] for r in records)
    uncited = sum(1 for r in records if r["cited"] == 0)
    print(f"\nAdded {len(new)} sentences; {out} now has {len(records)}")
    print(f"  by speaker: {dict(by_speaker)}")
    print(f"  by mode: {dict(by_mode)}")
    print(f"  sentences without a citation: {uncited}")


if __name__ == "__main__":
    main()
