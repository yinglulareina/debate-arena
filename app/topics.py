"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Suggest debate topics for a pair of speakers.

Podcast episodes are divided into chapters with titles written by the
podcast team, such as "Limits of LLMs" or "Open source". A topic works for
a debate only if both speakers have a chapter about it. We embed the chapter
a debate only if both speakers have a chapter about it.

Main method: the local LLM reads both title lists, picks the titles that are
about the same subject ("Should AI be open-sourced?" with "Open source") and
writes a neutral question for each pair. Its answer is checked against the
real titles.

Fallback without an LLM: pair up titles by the cosine similarity of their
embeddings. This is reliable only for near-identical titles, so it uses a
high threshold.
"""

import re

import numpy as np

from app import prompts

# Chapters that every episode has and that are not a debate topic.
SKIP = {"introduction", "intro", "outro", "closing", "conclusion"}
MIN_SEGMENTS = 2   # a chapter with one segment is too thin for a turn


def usable_titles(counts):
    """
    Chapter titles with enough segments, most segments first. Titles with
    the same number of segments are sorted alphabetically, so the order does
    not depend on the order in which the database returns the segments.
    """
    titles = [title for title, n in counts.items()
              if n >= MIN_SEGMENTS and title.lower() not in SKIP]
    return sorted(titles, key=lambda title: (-counts[title], title))


def match_chapters(index, a, b, limit=6, min_similarity=0.5):
    """
    Pair up chapter titles of speakers a and b, most similar first.

    Each title is used at most once (greedy one-to-one matching), so the
    topics cover different subjects. Returns a list of dicts with "a", "b"
    (chapter titles) and "similarity".
    """
    titles_a = usable_titles(index.chapters(a))
    titles_b = usable_titles(index.chapters(b))
    if not titles_a or not titles_b:
        return []
    # The embedder returns normalized vectors, so a dot product is a cosine.
    # Scores are rounded so that tiny floating-point differences between
    # machines (CPU, GPU, BLAS library) do not change the result.
    vectors_a = np.asarray(index.embedder.embed(titles_a), dtype=float)
    vectors_b = np.asarray(index.embedder.embed(titles_b), dtype=float)
    scores = np.round(vectors_a @ vectors_b.T, 4)

    # All (i, j) pairs, best score first. Equal scores are ordered by the
    # position of the titles, so ties are broken the same way everywhere
    # (np.argsort alone does not guarantee an order for equal values).
    pairs = sorted(((i, j) for i in range(len(titles_a)) for j in range(len(titles_b))),
                   key=lambda pair: (-scores[pair], pair[0], pair[1]))
    matches, used_a, used_b = [], set(), set()
    for i, j in pairs:
        if scores[i, j] < min_similarity or len(matches) == limit:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matches.append({"a": titles_a[i], "b": titles_b[j],
                        "similarity": round(float(scores[i, j]), 3)})
    return matches


def fallback_topic(match):
    """Topic text when no question is available: the shorter chapter title."""
    return min((match["a"], match["b"]), key=len)


# Labels copied from the answer format in the prompt, e.g. "question: ...".
FIELD_LABEL = re.compile(r"^(?:question|topic|[ab] title|title)\s*:\s*", re.IGNORECASE)


def clean(text):
    """
    Remove list markers, quotes and copied field labels ("question:") that a
    model may put around a title or a question.
    """
    text = text.strip().lstrip("-*0123456789.) ").strip().strip('"\u201c\u201d').strip()
    return FIELD_LABEL.sub("", text).strip().strip('"\u201c\u201d').strip()


def match_with_llm(index, a, b, names, llm, limit=6, max_titles=40):
    """
    Ask the local LLM which chapter titles of the two speakers are about the
    same subject.

    The model must copy the titles. A line is kept only if both titles
    really exist in the speakers' chapter lists, so an invented title cannot
    become a topic. Returns a list of dicts with "a", "b" and "topic".
    """
    titles_a = usable_titles(index.chapters(a))[:max_titles]
    titles_b = usable_titles(index.chapters(b))[:max_titles]
    if not titles_a or not titles_b:
        return []
    system, user = prompts.topics_prompt(names[a], titles_a, names[b], titles_b, limit)
    # Temperature 0 (greedy decoding), so the same pair gives the same
    # suggestions every time on the same model.
    text = llm.complete(system, user, task="topics", temperature=0.0, max_tokens=320)

    known_a = {title.lower(): title for title in titles_a}
    known_b = {title.lower(): title for title in titles_b}
    matches, used_a, used_b = [], set(), set()
    for line in text.splitlines():
        parts = [clean(part) for part in line.split("|")]
        if len(parts) != 3:
            continue
        title_a = known_a.get(parts[0].lower())
        title_b = known_b.get(parts[1].lower())
        if not title_a or not title_b or title_a in used_a or title_b in used_b:
            continue
        used_a.add(title_a)
        used_b.add(title_b)
        match = {"a": title_a, "b": title_b}
        match["topic"] = parts[2] if parts[2].endswith("?") else fallback_topic(match)
        matches.append(match)
        if len(matches) == limit:
            break
    return matches


def support(index, speaker, topic, k=3):
    """
    How much material a speaker has on a topic: the mean similarity of the
    speaker's k best segments for the topic text. This is the same search
    the debate runs for the first question.
    """
    hits = index.search(speaker, topic, k=k)
    if len(hits) < k:
        return 0.0
    return sum(similarity for _, similarity in hits) / k


def suggest_topics(index, a, b, names, llm=None, limit=6, min_similarity=0.6,
                   min_support=0.0):
    """
    Return topic suggestions for speakers a and b: dicts with "topic" (text
    for the topic field), "a", "b" (the chapter titles it comes from) and
    "support" (see below).

    With an LLM, the model matches the chapter titles and writes a question
    for each match. Without one, or if the model returns nothing usable,
    titles are matched by embedding similarity and the topic is the chapter
    title itself.

    The model's matches are not trusted blindly. Every topic is checked with
    a real search: "support" is the weaker of the two speakers' material on
    it. Topics below min_support are dropped and the rest are sorted so that
    the topic with the most material on both sides comes first.
    """
    matches = []
    if llm is not None:
        try:
            matches = match_with_llm(index, a, b, names, llm, limit=limit)
        except Exception:
            matches = []
    if not matches:
        matches = match_chapters(index, a, b, limit=limit, min_similarity=min_similarity)
        for match in matches:
            match["topic"] = fallback_topic(match)
    for match in matches:
        match["support"] = round(min(support(index, a, match["topic"]),
                                     support(index, b, match["topic"])), 3)
    matches = [m for m in matches if m["support"] >= min_support]
    return sorted(matches, key=lambda m: (-m["support"], m["a"], m["b"]))
