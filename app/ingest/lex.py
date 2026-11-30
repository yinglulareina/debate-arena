"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Parser for official Lex Fridman Podcast transcript pages
(https://lexfridman.com/<episode>-transcript/).

Each entry on the page has a speaker name, a timestamp that links to the
YouTube video at that second, and the text. We turn the page into a list of
speaker turns. Splitting turns into database segments happens in segment.py.
"""

import re

from app.ingest.clean import clean_text

# The page is a sequence of chapter headings and transcript entries. This
# pattern finds both in page order: group 1 is a chapter title, group 2 is
# the inside of one entry.
BLOCK = re.compile(
    r'<h2[^>]*id="chapter[^"]*"[^>]*>(.*?)</h2>'
    r'|<div class="ts-segment">(.*?)</div>', re.DOTALL)
NAME = re.compile(r'<span class="ts-name">(.*?)</span>', re.DOTALL)
TEXT = re.compile(r'<span class="ts-text">(.*?)</span>\s*$', re.DOTALL)
# Timestamp link, e.g. href="https://youtube.com/watch?v=5t1vTLU7s40&t=32".
# In the page source the "&" is written as an HTML entity (&#038; or &amp;).
LINK = re.compile(
    r'href="https?://(?:www\.)?youtube\.com/watch\?v=([\w-]{6,})(?:&#0?38;|&amp;|&)t=(\d+)"')
TITLE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
TAG = re.compile(r"<[^>]+>")


def strip_tags(fragment):
    return clean_text(TAG.sub(" ", fragment))


def parse_title(page):
    m = TITLE.search(page)
    if not m:
        return ""
    title = strip_tags(m.group(1))
    # "Transcript for X | Lex Fridman Podcast #416 - Lex Fridman"
    title = re.sub(r"^Transcript for\s+", "", title)
    title = re.sub(r"\s+-\s+Lex Fridman$", "", title)
    return title


def parse_transcript(page):
    """
    Parse one transcript page.

    Returns (title, video_id, turns). Each turn is a dict with keys
    "speaker", "start_sec", "text" and "chapter" (the title of the chapter
    the turn belongs to). A speaker name is only printed when the speaker
    changes, so entries without a name continue the last speaker.
    """
    title = parse_title(page)
    turns = []
    video_id = ""
    speaker = ""
    chapter = ""
    for heading, block in BLOCK.findall(page):
        if heading:
            chapter = strip_tags(heading)
            continue
        name = NAME.search(block)
        if name and strip_tags(name.group(1)):
            speaker = strip_tags(name.group(1))
        link = LINK.search(block)
        text = TEXT.search(block)
        if not link or not text or not speaker:
            continue
        video_id = video_id or link.group(1)
        body = strip_tags(text.group(1))
        if body:
            turns.append({"speaker": speaker,
                          "start_sec": float(link.group(2)),
                          "text": body,
                          "chapter": chapter})
    if not turns:
        turns, video_id = parse_plain(page)
    return title, video_id, turns


def parse_plain(page):
    """
    Fallback when the page layout changes: find every timestamp link and
    read the name just before it and the text up to the next link.
    """
    turns = []
    video_id = ""
    speaker = ""
    links = list(LINK.finditer(page))
    for i, link in enumerate(links):
        end = links[i + 1].start() if i + 1 < len(links) else len(page)
        # Text of the entry: from the end of this <a>...</a> to the next link.
        close = page.find("</a>", link.end())
        if close == -1 or close > end:
            continue
        body = page[close + 4:end]
        # The next entry's name sits right before the next link; cut it off.
        body = re.sub(r"<(span|strong|b)[^>]*>[^<]{2,40}</\1>\s*(<[^>]+>\s*)*<a[^>]*$",
                      " ", body)
        # Name of this entry: last short tagged text before the link.
        before = page[max(0, link.start() - 300):link.start()]
        names = re.findall(r">([A-Z][\w.'\- ]{1,40})<", before)
        if names:
            speaker = clean_text(names[-1])
        text = strip_tags(body)
        if speaker and text:
            video_id = video_id or link.group(1)
            turns.append({"speaker": speaker,
                          "start_sec": float(link.group(2)),
                          "text": text})
    return turns, video_id
