"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Text cleaning shared by all data sources.
"""

import html
import re

# Caption noise such as [Music], [Applause], (laughs).
NOISE = re.compile(r"\[(music|applause|laughter|laughs|inaudible|crosstalk)[^\]]*\]"
                   r"|\((laughs|laughter|applause|inaudible)\)", re.IGNORECASE)
URL = re.compile(r"https?://\S+")
SPACES = re.compile(r"\s+")


def clean_text(text):
    """Decode HTML entities, drop caption noise and collapse whitespace."""
    text = html.unescape(text)
    text = text.replace(" ", " ")
    text = NOISE.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def clean_post(text):
    """Clean a post on X: also remove links and leading @mentions."""
    text = clean_text(text)
    # Some datasets lost the "&" of "&amp;" and contain a bare "amp;".
    text = re.sub(r"(?<![&\w])amp;", "&", text)
    text = URL.sub(" ", text)
    text = re.sub(r"^(@\w+\s+)+", "", text)
    return SPACES.sub(" ", text).strip()


def split_sentences(text):
    """Split text into sentences on ., ! or ? followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def word_count(text):
    return len(text.split())
