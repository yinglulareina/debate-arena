"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Step 1 of the data pipeline: download raw data into data/raw/.

    python scripts/fetch_data.py

What is downloaded:
  - every official Lex Fridman Podcast transcript  -> data/raw/lex/*.html
    (the list comes from scripts/discover_lex.py and is created here if it
    does not exist yet)
  - optional sources listed in config/sources.json:
      extra transcript pages, captions of single-speaker talks on YouTube
      (data/raw/youtube/*.json), post datasets on Zenodo
      (data/raw/posts/<speaker>/*.csv)

Files that already exist are skipped, so the script can be stopped and run
again. Only raw files are saved here; parsing happens in
scripts/build_segments.py.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings, load_sources  # noqa: E402
from discover_lex import USER_AGENT, discover  # noqa: E402


def download(url, target):
    """Download url to target. Returns "saved", "skipped" or "failed"."""
    if target.exists() and target.stat().st_size > 0:
        return "skipped"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except Exception as error:
        print(f"  FAILED {url}: {error}")
        return "failed"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    time.sleep(1)  # be polite to the server
    return "saved"


def slug_from_url(url):
    return url.rstrip("/").split("/")[-1]


def fetch_lex(settings, sources, raw_dir):
    index_file = raw_dir / "lex_index.json"
    if index_file.exists():
        urls = json.loads(index_file.read_text(encoding="utf-8"))
    else:
        urls = discover(settings)
    urls = list(dict.fromkeys(urls + sources.get("extra_lex_transcripts", [])))
    print(f"Lex Fridman transcripts: {len(urls)} pages")
    counts = {"saved": 0, "skipped": 0, "failed": 0}
    for number, url in enumerate(urls, start=1):
        status = download(url, raw_dir / "lex" / f"{slug_from_url(url)}.html")
        counts[status] += 1
        if status == "saved":
            print(f"  {number}/{len(urls)} {slug_from_url(url)}", flush=True)
    print(f"  {counts}")


def fetch_zenodo(sources, raw_dir):
    datasets = sources.get("post_datasets", [])
    if not datasets:
        return
    print("Post datasets (Zenodo)")
    for item in datasets:
        api = f"https://zenodo.org/api/records/{item['zenodo_record']}"
        request = urllib.request.Request(api, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                meta = json.load(response)
        except Exception as error:
            print(f"  FAILED {api}: {error}")
            continue
        for entry in meta.get("files", []):
            name = entry["key"]
            if name.lower().endswith(".csv"):
                status = download(entry["links"]["self"],
                                  raw_dir / "posts" / item["speaker"] / name)
                print(f"  {status} {name}")


def fetch_youtube(sources, raw_dir):
    talks = sources.get("youtube_talks", [])
    if not talks:
        return
    print("YouTube captions")
    from youtube_transcript_api import YouTubeTranscriptApi
    api = YouTubeTranscriptApi()
    for item in talks:
        target = raw_dir / "youtube" / f"{item['video_id']}.json"
        if target.exists():
            continue
        try:
            fetched = api.fetch(item["video_id"], languages=["en"])
        except Exception as error:
            print(f"  FAILED {item['video_id']}: {error}")
            continue
        snippets = [{"text": s.text, "start": s.start, "duration": s.duration}
                    for s in fetched]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(snippets), encoding="utf-8")
        print(f"  saved {target.name} ({len(snippets)} caption lines)")
        time.sleep(1)


def main():
    settings = load_settings()
    sources = load_sources(settings.sources_file)
    raw_dir = settings.data_dir / "raw"
    fetch_lex(settings, sources, raw_dir)
    fetch_zenodo(sources, raw_dir)
    fetch_youtube(sources, raw_dir)
    print(f"Done. Raw files are in {raw_dir}")


if __name__ == "__main__":
    main()
