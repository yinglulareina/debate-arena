"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Helpers for the text that the LLM streams back.

The LLM writes sentences that end with citation markers such as [2] or
[1][3]. SentenceStream cuts the token stream into complete sentences as soon
as they are finished, so each sentence can be shown and checked right away.
parse_citations separates the plain sentence from its citation numbers.
"""

import re

# End of a sentence: ., ! or ?, optional closing quote, optional citation
# markers, then whitespace and the first character of the next sentence.
# The next character must not be "[": that could be a citation marker of
# the current sentence that has not arrived completely yet.
BOUNDARY = re.compile(
    r"[.!?][\"'”)]*(?:\s*\[\d+(?:\s*,\s*\d+)*\])*(\s+)(?=[^\s\[])")
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Words that end with a period without ending the sentence.
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "vs", "etc", "e.g", "i.e",
                 "u.s", "u.k", "no", "st", "jr", "sr", "inc"}


def last_word(text):
    words = re.findall(r"[\w.]+", text)
    return words[-1].lower().rstrip(".") if words else ""


def find_boundary(text):
    """Return the index where the first complete sentence ends, or None."""
    for match in BOUNDARY.finditer(text):
        before = text[:match.start() + 1]
        word = last_word(before)
        # Skip abbreviations and single-letter initials such as "J. Smith".
        if text[match.start()] == "." and (word in ABBREVIATIONS or
                                           (len(word) == 1 and word.isalpha()
                                            and word != "i" and word != "a")):
            continue
        return match.start(1)
    return None


class SentenceStream:
    """Collect streamed text and hand out sentences when they are complete."""

    def __init__(self):
        self.buffer = ""

    def feed(self, chunk):
        """Add new text. Returns the list of sentences completed by it."""
        self.buffer += chunk
        sentences = []
        while True:
            cut = find_boundary(self.buffer)
            if cut is None:
                break
            sentences.append(self.buffer[:cut].strip())
            self.buffer = self.buffer[cut:].lstrip()
        return [s for s in sentences if s]

    def flush(self):
        """Return what is left when the stream ends (may be empty)."""
        rest, self.buffer = self.buffer.strip(), ""
        return rest


def parse_citations(sentence, max_number):
    """
    Split a sentence into its text and its citation numbers.

    "LLMs lack a world model [2][5]." -> ("LLMs lack a world model.", [2, 5])
    Numbers outside 1..max_number are ignored because they do not refer to a
    retrieved excerpt.
    """
    numbers = []
    for group in CITATION.findall(sentence):
        for part in group.split(","):
            n = int(part)
            if 1 <= n <= max_number and n not in numbers:
                numbers.append(n)
    text = CITATION.sub("", sentence)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)   # no space before punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text, numbers
