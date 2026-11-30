"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Load posts from X as segments. One post is one segment.

Two file formats are supported:
  1. CSV files of a public dataset (for example the Zenodo record of Elon
     Musk's posts). Column names differ between datasets, so we look for the
     columns by a list of common names.
  2. JSON Lines written by scripts/fetch_x_posts.py from the official X API.
"""

import csv
import hashlib
import json
import re
import urllib.parse
from datetime import date as Date, timedelta

from app.ingest.clean import clean_post, word_count
from app.schema import Segment

MIN_CHARS = 50   # shorter posts are mostly reactions without content
MIN_WORDS = 8

TEXT_COLUMNS = ["text", "tweet", "full_text", "content", "fulltext", "tweet_text"]
ID_COLUMNS = ["id", "tweet_id", "tweetid", "id_str", "status_id"]
DATE_COLUMNS = ["created_at", "createdat", "date", "timestamp", "datetime", "time"]
TYPE_COLUMNS = ["type", "tweet_type", "kind"]


def find_column(fieldnames, candidates):
    """Return the first column whose lower-case name is in candidates."""
    lookup = {name.strip().lower().replace(" ", "_"): name for name in fieldnames}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None


def iso_date(value):
    """
    Return the date of a timestamp as YYYY-MM-DD, or "" if it is unknown.

    Two formats are handled: ISO timestamps ("2024-03-13T10:00:00Z") and the
    day-month-year format of the Zenodo dataset ("23-01-25 17:49").
    """
    value = (value or "").strip()
    m = re.search(r"\d{4}-\d{2}-\d{2}", value)
    if m:
        return m.group(0)
    m = re.match(r"(\d{1,2})-(\d{1,2})-(\d{2})\b", value)
    if m:
        day, month, year = (int(g) for g in m.groups())
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"20{year:02d}-{month:02d}-{day:02d}"
    return ""


def is_useful(text):
    return len(text) >= MIN_CHARS and word_count(text) >= MIN_WORDS


def search_url(handle, text, date):
    """
    Link to an X search that finds one post by its author, wording and day.

    Used when a dataset lost the post id (ids saved by a spreadsheet program
    are rounded to "1.83E+18"), so a direct link cannot be built.
    """
    words = re.findall(r"[A-Za-z0-9']+", text)[:8]
    query = f'from:{handle} "{" ".join(words)}"'
    if date:
        day = Date.fromisoformat(date)
        query += f" since:{day} until:{day + timedelta(days=1)}"
    return "https://x.com/search?f=live&q=" + urllib.parse.quote(query)


def make_segment(speaker, handle, post_id, text, date):
    """post_id is the numeric id as a string, or "" if it is unknown."""
    if post_id:
        key = post_id
        url = f"https://x.com/{handle}/status/{post_id}"
    else:
        # Stable id from the text, so rebuilding the data gives the same ids.
        key = "t" + hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
        url = search_url(handle, text, date)
    return Segment(
        id=f"{speaker}-x-{key}",
        speaker=speaker,
        source_type="tweet",
        title="Post on X",
        url=url,
        text=text,
        date=date,
    )


def load_csv(path, speaker, handle, include_replies=True):
    """
    Read a CSV dataset of posts.

    Reposts are always skipped because the text is not the speaker's own.
    Replies are kept by default: many long replies contain real opinions.
    Returns (segments, stats) where stats counts why rows were dropped and
    how many kept posts have no usable id.
    """
    segments, seen = [], set()
    stats = {"rows": 0, "kept": 0, "repost": 0, "reply": 0, "short": 0,
             "duplicate": 0, "no_id": 0}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        text_col = find_column(reader.fieldnames, TEXT_COLUMNS)
        id_col = find_column(reader.fieldnames, ID_COLUMNS)
        date_col = find_column(reader.fieldnames, DATE_COLUMNS)
        type_col = find_column(reader.fieldnames, TYPE_COLUMNS)
        if text_col is None:
            raise ValueError(f"No text column in {path}: {reader.fieldnames}")
        for row in reader:
            stats["rows"] += 1
            raw = row.get(text_col) or ""
            kind = (row.get(type_col) or "").lower() if type_col else ""
            if "retweet" in kind or "repost" in kind or raw.startswith("RT @"):
                stats["repost"] += 1
                continue
            if "repl" in kind and not include_replies:
                stats["reply"] += 1
                continue
            text = clean_post(raw)
            if not is_useful(text):
                stats["short"] += 1
                continue
            # Ids are wrapped in quotes in some exports ('1882440483512946725')
            # so that spreadsheet programs do not round them.
            post_id = (row.get(id_col) or "").strip().strip("'\"") if id_col else ""
            # Ids in scientific notation ("1.83E+18") are rounded and useless.
            if not post_id.isdigit():
                post_id = ""
            if text in seen or (post_id and post_id in seen):
                stats["duplicate"] += 1
                continue
            seen.update((post_id or text, text))
            if not post_id:
                stats["no_id"] += 1
            date = iso_date(row.get(date_col)) if date_col else ""
            segments.append(make_segment(speaker, handle, post_id, text, date))
    stats["kept"] = len(segments)
    return segments, stats


def load_jsonl(path, speaker, handle):
    """Read posts saved by scripts/fetch_x_posts.py (one JSON object per line)."""
    segments, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            post = json.loads(line)
            text = clean_post(post.get("text", ""))
            post_id = str(post.get("id", ""))
            if not is_useful(text) or post_id in seen:
                continue
            seen.add(post_id)
            segments.append(make_segment(speaker, handle, post_id, text,
                                         iso_date(post.get("created_at"))))
    return segments
