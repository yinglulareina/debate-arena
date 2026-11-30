"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Optional: download a speaker's own posts with the official X API (v2).

    export X_BEARER_TOKEN=...
    python scripts/fetch_x_posts.py lecun --max 3000

The X API is pay-per-use (each post that is returned is billed), so the
script asks for confirmation and stops at --max posts. Reposts and replies
are excluded by the API query. Output: data/raw/posts/<speaker>/x_api.jsonl
"""

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import load_settings, load_sources  # noqa: E402

API = "https://api.x.com/2"


def get(path, params, token):
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("speaker")
    parser.add_argument("--max", type=int, default=1000, help="stop after this many posts")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()

    token = os.environ.get("X_BEARER_TOKEN")
    if not token:
        sys.exit("Set X_BEARER_TOKEN first.")
    settings = load_settings()
    handle = load_sources(settings.sources_file)["speakers"][args.speaker]["x_handle"]

    if not args.yes:
        answer = input(f"Download up to {args.max} posts of @{handle}? "
                       "Each returned post is billed by X. [y/N] ")
        if answer.strip().lower() != "y":
            sys.exit("Cancelled.")

    user_id = get(f"/users/by/username/{handle}", {}, token)["data"]["id"]
    out = settings.data_dir / "raw" / "posts" / args.speaker / "x_api.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    count, page_token = 0, None
    with open(out, "w", encoding="utf-8") as f:
        while count < args.max:
            params = {
                "max_results": min(100, max(5, args.max - count)),
                "exclude": "retweets,replies",
                "tweet.fields": "created_at,note_tweet",
            }
            if page_token:
                params["pagination_token"] = page_token
            page = get(f"/users/{user_id}/tweets", params, token)
            for post in page.get("data", []):
                # Long posts keep their full text in note_tweet.
                text = post.get("note_tweet", {}).get("text") or post["text"]
                f.write(json.dumps({"id": post["id"], "text": text,
                                    "created_at": post.get("created_at", "")}) + "\n")
                count += 1
            page_token = page.get("meta", {}).get("next_token")
            print(f"  {count} posts")
            if not page_token:
                break
    print(f"Wrote {count} posts to {out}")


if __name__ == "__main__":
    main()
