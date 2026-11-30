"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

List every Lex Fridman Podcast episode that has an official transcript.

    python scripts/discover_lex.py

The episode index page links to a "<episode>-transcript" page for each
episode that has one. We collect these links and save them to
data/raw/lex_index.json. Nothing else is downloaded here.
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings  # noqa: E402

INDEX_URL = "https://lexfridman.com/podcast/"
USER_AGENT = "Mozilla/5.0 (CS6120 course project; contact lu.y7@northeastern.edu)"
TRANSCRIPT_LINK = re.compile(r'href="(https://lexfridman\.com/[\w-]+-transcript)/?"')


def discover(settings):
    """Download the index page and return the transcript URLs, newest first."""
    request = urllib.request.Request(INDEX_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        page = response.read().decode("utf-8", errors="replace")
    # Keep the order of the page and drop repeated links.
    urls = [u + "/" for u in dict.fromkeys(TRANSCRIPT_LINK.findall(page))]
    out = settings.data_dir / "raw" / "lex_index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(urls, indent=1), encoding="utf-8")
    return urls


def main():
    settings = load_settings()
    urls = discover(settings)
    print(f"Episodes with a transcript: {len(urls)}")
    for url in urls[:5]:
        print(f"  {url}")
    print("  ...")
    for url in urls[-3:]:
        print(f"  {url}")
    print(f"Wrote {settings.data_dir / 'raw' / 'lex_index.json'}")


if __name__ == "__main__":
    main()
