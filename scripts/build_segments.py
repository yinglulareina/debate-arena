"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Step 2 of the data pipeline: parse the raw files into database entries.

    python scripts/build_segments.py                # podcasts and talks
    python scripts/build_segments.py --with-posts   # also posts on X

Output:
  data/segments.jsonl   one database entry per line (see app/schema.py)
  data/speakers.json    every speaker with display name and entry count

Every guest of every transcript becomes a speaker. The script prints the
speakers with the most material and whether the total reaches the 10,000
entries required for the project.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings, load_sources  # noqa: E402
from app.ingest import lex, tweets  # noqa: E402
from app.ingest.segment import (captions_to_turns, episode_segments,  # noqa: E402
                                portrait_videos, speaker_key, turns_to_segments)

REQUIRED_ENTRIES = 10_000


def segments_from_lex(raw_dir, names):
    """Parse every downloaded transcript page. Fills names (key -> name)."""
    segments = []
    episodes = Counter()
    empty = []
    pages = sorted((raw_dir / "lex").glob("*.html"))
    for path in pages:
        title, video_id, turns = lex.parse_transcript(path.read_text(encoding="utf-8"))
        url = f"https://lexfridman.com/{path.stem}/"
        guests = episode_segments(turns, title, url, video_id)
        if not any(guests.values()):
            empty.append(path.name)
            continue
        for name, found in guests.items():
            if not found:
                continue
            names.setdefault(speaker_key(name), name)
            episodes[speaker_key(name)] += 1
            segments.extend(found)
    print(f"  {len(pages)} pages, {len(pages) - len(empty)} with guest segments")
    if empty:
        print(f"  no segments from: {', '.join(empty)}")
    return segments, episodes


def segments_from_youtube(sources, raw_dir, names):
    segments = []
    for item in sources.get("youtube_talks", []):
        path = raw_dir / "youtube" / f"{item['video_id']}.json"
        if not path.exists():
            print(f"  missing {path.name} (run scripts/fetch_data.py)")
            continue
        snippets = json.loads(path.read_text(encoding="utf-8"))
        name = item["speaker"]
        key = speaker_key(name)
        names.setdefault(key, name)
        turns = captions_to_turns(snippets, name)
        last = snippets[-1]["start"] + snippets[-1]["duration"] if snippets else None
        found = turns_to_segments(
            turns, key, name, "talk", item.get("title", "Talk"),
            f"https://www.youtube.com/watch?v={item['video_id']}", item["video_id"],
            id_prefix=f"{key}-yt-{item['video_id']}",
            date=item.get("date", ""), episode_end=last)
        print(f"  {path.name}: {len(found)} segments")
        segments.extend(found)
    return segments


def segments_from_posts(sources, raw_dir, direct_links_only=True):
    """
    Load posts from data/raw/posts/<speaker key>/.

    By default only posts with a real id are kept, because only those can be
    cited with a direct link.
    """
    segments = []
    posts_dir = raw_dir / "posts"
    if not posts_dir.exists():
        return segments
    for folder in sorted(p for p in posts_dir.iterdir() if p.is_dir()):
        key = folder.name
        handle = sources.get("x_handles", {}).get(key)
        if not handle:
            print(f"  skip {key}: no entry in x_handles of config/sources.json")
            continue
        # A post can appear in several files, and only some copies have a
        # usable id. Keep one copy per text and prefer the one with an id.
        by_text = {}
        for path in sorted(folder.iterdir()):
            if path.suffix == ".csv":
                found, stats = tweets.load_csv(path, key, handle)
                print(f"  {path.name}: {stats}")
            elif path.suffix == ".jsonl":
                found = tweets.load_jsonl(path, key, handle)
                print(f"  {path.name}: {len(found)} posts")
            else:
                continue
            for segment in found:
                current = by_text.get(segment.text)
                if current is None or ("/search?" in current.url
                                       and "/status/" in segment.url):
                    by_text[segment.text] = segment
        kept = [s for s in by_text.values()
                if "/status/" in s.url or not direct_links_only]
        print(f"  {key}: {len(by_text)} posts, {len(kept)} kept")
        segments.extend(kept)
    return segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-posts", action="store_true",
                        help="also include posts on X that have a direct link")
    parser.add_argument("--all-posts", action="store_true",
                        help="with --with-posts: keep posts without an id too")
    args = parser.parse_args()

    settings = load_settings()
    sources = load_sources(settings.sources_file)
    raw_dir = settings.data_dir / "raw"
    names = {}

    print("Podcast transcripts")
    segments, episodes = segments_from_lex(raw_dir, names)
    print("Talks")
    segments += segments_from_youtube(sources, raw_dir, names)
    if args.with_posts:
        print("Posts")
        segments += segments_from_posts(sources, raw_dir,
                                        direct_links_only=not args.all_posts)

    out = settings.data_dir / "segments.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for segment in segments:
            f.write(json.dumps(segment.to_dict(), ensure_ascii=False) + "\n")

    counts = Counter(s.speaker for s in segments)
    portraits = portrait_videos(segments, sources.get("portraits"))
    speakers = {key: {"name": names.get(key, key), "entries": counts[key],
                      "portrait": portraits.get(key, ""),
                      "episodes": episodes.get(key, 0)}
                for key in sorted(counts)}
    with open(settings.data_dir / "speakers.json", "w", encoding="utf-8") as f:
        json.dump(speakers, f, indent=1, ensure_ascii=False)

    by_type = Counter(s.source_type for s in segments)
    words = sum(len(s.text.split()) for s in segments)
    offered = sum(1 for n in counts.values() if n >= settings.min_speaker_entries)
    print("\nSummary")
    print(f"  entries by source: {dict(by_type)}")
    print(f"  speakers: {len(counts)} "
          f"({offered} with at least {settings.min_speaker_entries} entries)")
    print(f"  words: {words:,} (mean {words // max(1, len(segments))} per entry)")
    print(f"  speakers with a portrait (episode thumbnail): "
          f"{sum(1 for info in speakers.values() if info['portrait'])}")
    print("  speakers with the most entries:")
    for key, n in counts.most_common(15):
        print(f"    {speakers[key]['name']:28s} {n:5d}  ({speakers[key]['episodes']} episodes)")
    for key in sources.get("default_pair", []):
        print(f"  default speaker {key}: {counts.get(key, 0)} entries")
    total = len(segments)
    status = "OK" if total >= REQUIRED_ENTRIES else "BELOW REQUIREMENT"
    print(f"  total {total} (required {REQUIRED_ENTRIES}): {status}")
    print(f"Wrote {out} and speakers.json")


if __name__ == "__main__":
    main()
