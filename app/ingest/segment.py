"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Turn speaker turns into database segments of about one minute.

A long answer is split at sentence boundaries. The transcript only gives the
start time of a turn, so the start time of each piece inside a turn is
estimated from its word position (speech rate is close to constant).
"""

import re

from app.ingest.clean import split_sentences, word_count
from app.schema import Segment

MAX_WORDS = 170   # about 60-70 seconds of speech
MIN_WORDS = 25    # shorter pieces carry too little content to cite
MIN_GUEST_TURNS = 10   # labels with fewer turns are not real guests

# Labels that are not a guest: the host and unnamed voices ("Speaker 1").
# The host is labeled "Lex Fridman" in most episodes and "Lex" in a few.
HOSTS = {"lex fridman", "lex"}
UNNAMED = re.compile(r"^(speaker|guest|unknown|audience|interviewer|music)( \d+)?$",
                     re.IGNORECASE)


def speaker_key(name):
    """Turn a display name into a key: "Yann LeCun" -> "yann-lecun"."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "speaker"


def episode_guests(turns):
    """Names of the guests in one episode, most turns first."""
    counts = {}
    for turn in turns:
        name = turn["speaker"].strip()
        if name and name.lower() not in HOSTS and not UNNAMED.match(name):
            counts[name] = counts.get(name, 0) + 1
    return [name for name, n in sorted(counts.items(), key=lambda item: -item[1])
            if n >= MIN_GUEST_TURNS]


def portrait_videos(segments, overrides=None):
    """
    Choose one video per speaker whose thumbnail can serve as a portrait.

    The thumbnail of an episode shows its guest, so it can stand for a
    speaker only if the speaker was the only guest. Among those episodes we
    take the one with the most segments. Speakers who only appear in
    episodes with several guests get no portrait, unless one is given in
    overrides (speaker key -> video id).
    """
    per_speaker = {}   # speaker -> {video id: number of segments}
    guests = {}        # video id -> set of speakers
    for segment in segments:
        if not segment.video_id:
            continue
        counts = per_speaker.setdefault(segment.speaker, {})
        counts[segment.video_id] = counts.get(segment.video_id, 0) + 1
        guests.setdefault(segment.video_id, set()).add(segment.speaker)
    portraits = {}
    for speaker, counts in per_speaker.items():
        solo = [video for video in counts if len(guests[video]) == 1]
        if solo:
            portraits[speaker] = max(solo, key=lambda video: counts[video])
    portraits.update(overrides or {})
    return portraits


def episode_segments(turns, title, url, video_id):
    """
    Build the segments of every guest in one podcast episode.

    Returns a dict from guest name to that guest's list of segments. An
    episode can have several guests; each gets only their own words.
    """
    result = {}
    for name in episode_guests(turns):
        key = speaker_key(name)
        result[name] = turns_to_segments(
            turns, key, name, "podcast", title, url, video_id,
            id_prefix=f"{key}-lex-{video_id}")
    return result


def same_speaker(label, name):
    """Compare a transcript label with a speaker name, ignoring case."""
    return label.strip().lower() == name.strip().lower()


def chunk_sentences(sentences, max_words=MAX_WORDS):
    """Greedily pack sentences into chunks of at most max_words words."""
    chunks, current, size = [], [], 0
    for sentence in sentences:
        n = word_count(sentence)
        if current and size + n > max_words:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(sentence)
        size += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def turns_to_segments(turns, speaker_key, speaker_name, source_type, title,
                      url, video_id, id_prefix, date="", episode_end=None):
    """
    Build segments for one speaker from the turns of one episode.

    turns: list of {"speaker", "start_sec", "text"} in time order.
    episode_end: end time of the last turn in seconds, if known.
    """
    segments = []
    question = ""
    pending = None  # short piece waiting to be merged with the next one
    for i, turn in enumerate(turns):
        if not same_speaker(turn["speaker"], speaker_name):
            # Remember the last thing the other person said as the question.
            question = turn["text"]
            pending = None
            continue
        start = turn["start_sec"]
        if i + 1 < len(turns):
            end = turns[i + 1]["start_sec"]
        else:
            end = episode_end if episode_end else start + word_count(turn["text"]) / 2.5
        total_words = max(1, word_count(turn["text"]))
        words_before = 0
        for chunk in chunk_sentences(split_sentences(turn["text"])):
            n = word_count(chunk)
            chunk_start = start + (end - start) * words_before / total_words
            chunk_end = start + (end - start) * (words_before + n) / total_words
            words_before += n
            if pending is not None:
                # Merge a short previous piece into this one.
                chunk = pending["text"] + " " + chunk
                chunk_start = pending["start"]
                pending = None
            if word_count(chunk) < MIN_WORDS:
                pending = {"text": chunk, "start": chunk_start}
                continue
            segments.append(Segment(
                id=f"{id_prefix}-{len(segments):04d}",
                speaker=speaker_key,
                source_type=source_type,
                title=title,
                url=url,
                text=chunk,
                start_sec=round(chunk_start, 1),
                end_sec=round(chunk_end, 1),
                video_id=video_id,
                date=date,
                question=question[-300:],
                chapter=turn.get("chapter", ""),
            ))
    return segments


def captions_to_turns(snippets, speaker_name):
    """
    Convert caption snippets of a single-speaker talk into turns.

    snippets: list of {"text", "start", "duration"}. Captions have no
    sentence punctuation in many videos, so we group them into blocks of
    about MAX_WORDS words and treat each block as one turn.
    """
    turns, words, start = [], [], None
    for snippet in snippets:
        if start is None:
            start = snippet["start"]
        words.extend(snippet["text"].split())
        if len(words) >= MAX_WORDS:
            turns.append({"speaker": speaker_name, "start_sec": float(start),
                          "text": " ".join(words)})
            words, start = [], None
    if len(words) >= MIN_WORDS:
        turns.append({"speaker": speaker_name, "start_sec": float(start),
                      "text": " ".join(words)})
    return turns
