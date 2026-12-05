"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Tests for parsing and segmenting the raw data.
"""

from app.ingest import lex, tweets
from app.ingest.clean import clean_post, clean_text
from app.schema import Segment
from app.ingest.segment import (captions_to_turns, episode_guests, episode_segments,
                                portrait_videos, speaker_key, turns_to_segments)

LONG = ("We need systems that learn how the world works. " * 30).strip()

PAGE = f"""
<html><head><title>Transcript for Jane Doe: Testing | Lex Fridman Podcast #999 - Lex Fridman</title></head>
<body>
<h2 id="chapter0_introduction"><span id="introduction">Introduction</span></h2>
<div class="ts-segment"><span class="ts-name">Jane Doe</span>
 <span class="ts-timestamp"><a href="https://youtube.com/watch?v=abcDEF12345&amp;t=0">(00:00:00)</a> </span>
 <span class="ts-text">I see the danger of this &#8220;concentration&#8221; of power.</span></div>
<div class="ts-segment"><span class="ts-name">Lex Fridman</span>
 <span class="ts-timestamp"><a href="https://youtube.com/watch?v=abcDEF12345&#038;t=32">(00:00:32)</a> </span>
 <span class="ts-text">Why do you think that?</span></div>
<h2 id="chapter1_power"><span id="power">Power &amp; history</span></h2>
<div class="ts-segment"><span class="ts-name">Jane Doe</span>
 <span class="ts-timestamp"><a href="https://youtube.com/watch?v=abcDEF12345&amp;t=44">(00:00:44)</a> </span>
 <span class="ts-text">{LONG}</span></div>
<div class="ts-segment"><span class="ts-name"></span>
 <span class="ts-timestamp"><a href="https://youtube.com/watch?v=abcDEF12345&amp;t=400">(00:06:40)</a> </span>
 <span class="ts-text">And one more thought [laughter] to finish this answer with enough words to keep it as its own piece of the transcript for the test here today.</span></div>
<div class="ts-segment"><span class="ts-name">Lex Fridman</span>
 <span class="ts-timestamp"><a href="https://youtube.com/watch?v=abcDEF12345&amp;t=420">(00:07:00)</a> </span>
 <span class="ts-text">Thanks.</span></div>
</body></html>
"""

# Same content without the ts-* classes, to exercise the fallback parser.
PLAIN_PAGE = """
<html><head><title>Transcript for Jane Doe: Testing</title></head><body>
<p><strong>Jane Doe</strong> <a href="https://youtube.com/watch?v=abcDEF12345&t=0">(00:00:00)</a> I see the danger.</p>
<p><strong>Lex Fridman</strong> <a href="https://youtube.com/watch?v=abcDEF12345&t=32">(00:00:32)</a> Why do you think that?</p>
<p><strong>Jane Doe</strong> <a href="https://youtube.com/watch?v=abcDEF12345&t=44">(00:00:44)</a> Because of history.</p>
</body></html>
"""


def test_clean_text():
    assert clean_text("a&amp;b  [Music]  c d (laughs)") == "a&b c d"
    assert clean_post("@someone @other I agree https://t.co/x  fully") == "I agree fully"


def test_parse_transcript():
    title, video_id, turns = lex.parse_transcript(PAGE)
    assert title == "Jane Doe: Testing | Lex Fridman Podcast #999"
    assert video_id == "abcDEF12345"
    assert [t["speaker"] for t in turns] == [
        "Jane Doe", "Lex Fridman", "Jane Doe", "Jane Doe", "Lex Fridman"]
    assert [t["start_sec"] for t in turns] == [0, 32, 44, 400, 420]
    assert turns[0]["text"] == "I see the danger of this “concentration” of power."
    assert "[laughter]" not in turns[3]["text"]
    assert [t["chapter"] for t in turns] == [
        "Introduction", "Introduction", "Power & history", "Power & history",
        "Power & history"]


def test_parse_transcript_fallback():
    title, video_id, turns = lex.parse_transcript(PLAIN_PAGE)
    assert video_id == "abcDEF12345"
    assert [(t["speaker"], t["start_sec"], t["text"]) for t in turns] == [
        ("Jane Doe", 0.0, "I see the danger."),
        ("Lex Fridman", 32.0, "Why do you think that?"),
        ("Jane Doe", 44.0, "Because of history."),
    ]


def test_turns_to_segments():
    _, video_id, turns = lex.parse_transcript(PAGE)
    segments = turns_to_segments(turns, "jane", "jane doe", "podcast", "Episode",
                                 "https://example.com", video_id, "jane-lex-x")
    # Only the guest's words become segments.
    assert segments and all(s.speaker == "jane" for s in segments)
    assert all("Why do you think" not in s.text for s in segments)
    # The long answer (270 words) is split into pieces of at most 170 words.
    assert all(len(s.text.split()) <= 170 + 30 for s in segments)
    assert len(segments) >= 3
    # Times are inside the turn and increase.
    starts = [s.start_sec for s in segments]
    assert starts == sorted(starts)
    assert 44 <= segments[0].start_sec < 400
    assert all(s.end_sec > s.start_sec for s in segments)
    # The interviewer question is kept as context.
    assert segments[0].question == "Why do you think that?"
    assert segments[0].chapter == "Power & history"
    assert len({s.id for s in segments}) == len(segments)
    assert segments[0].citation_url().endswith(f"v={video_id}&t={int(segments[0].start_sec)}s")


def test_episode_guests_and_segments():
    assert speaker_key("Yann LeCun") == "yann-lecun"
    assert speaker_key("Dylan Patel & Nathan Lambert") == "dylan-patel-nathan-lambert"
    answer = "This is a long enough answer to be kept as one segment. " * 4
    turns = []
    for i in range(12):
        turns.append({"speaker": "Lex Fridman", "start_sec": 100.0 * i, "text": "Question?"})
        turns.append({"speaker": "Jane Doe", "start_sec": 100.0 * i + 10, "text": answer})
        turns.append({"speaker": "John Roe", "start_sec": 100.0 * i + 50, "text": answer})
    # A label with only a few turns and an unnamed voice are not guests.
    turns.append({"speaker": "Speaker 1", "start_sec": 1300.0, "text": answer})
    turns.append({"speaker": "Brief Visitor", "start_sec": 1310.0, "text": answer})
    assert episode_guests(turns) == ["Jane Doe", "John Roe"]
    # The host is sometimes labeled by first name only; still not a guest.
    assert episode_guests(turns + [{"speaker": "Lex", "start_sec": 0.0, "text": "Hi"}] * 20) == [
        "Jane Doe", "John Roe"]

    guests = episode_segments(turns, "Episode", "https://example.com/e/", "vid12345678")
    assert set(guests) == {"Jane Doe", "John Roe"}
    assert len(guests["Jane Doe"]) == 12 and len(guests["John Roe"]) == 12
    assert all(s.speaker == "jane-doe" for s in guests["Jane Doe"])
    assert guests["John Roe"][0].id == "john-roe-lex-vid12345678-0000"
    ids = [s.id for found in guests.values() for s in found]
    assert len(ids) == len(set(ids))


def test_portrait_videos():
    def make(speaker, video, n):
        return [Segment(id=f"{speaker}-{video}-{i}", speaker=speaker, source_type="podcast",
                        title="T", url="u", text="x", video_id=video) for i in range(n)]
    segments = (make("solo", "vidA", 3) + make("solo", "vidB", 5)      # two own episodes
                + make("solo", "panel", 9) + make("guest", "panel", 4)  # shared episode
                + make("other", "panel", 2))
    portraits = portrait_videos(segments)
    # The own episode with the most segments wins; a shared episode never counts.
    assert portraits == {"solo": "vidB"}
    assert portrait_videos(segments, {"guest": "panel"}) == {"solo": "vidB", "guest": "panel"}


def test_captions_to_turns():
    snippets = [{"text": "word " * 10, "start": float(i * 4), "duration": 4.0}
                for i in range(40)]
    turns = captions_to_turns(snippets, "Jane Doe")
    # 400 words are grouped into blocks of 170, 170 and 60 words.
    assert [t["start_sec"] for t in turns] == [0.0, 68.0, 136.0]
    assert [len(t["text"].split()) for t in turns] == [170, 170, 60]


def test_load_posts_csv(tmp_path):
    path = tmp_path / "posts.csv"
    path.write_text(
        "Tweet ID,Text,Type,Timestamp\n"
        '111,"AI will be smarter than any single human by the end of next year, I think.",original,2024-03-13 10:00:00\n'
        '112,"True",reply,2024-03-14 10:00:00\n'
        '113,"RT @x: something long enough to pass the length filter easily here ok",retweet,2024-03-15 10:00:00\n'
        '114,"@someone The fundamental limit is electricity and chips, not the software itself.",reply,2024-03-16 10:00:00\n'
        '111,"AI will be smarter than any single human by the end of next year, I think.",original,2024-03-13 10:00:00\n',
        encoding="utf-8")
    segments, stats = tweets.load_csv(path, "musk", "elonmusk")
    assert [s.id for s in segments] == ["musk-x-111", "musk-x-114"]
    assert segments[0].url == "https://x.com/elonmusk/status/111"
    assert segments[0].date == "2024-03-13"
    assert segments[1].text.startswith("The fundamental limit")
    assert stats == {"rows": 5, "kept": 2, "repost": 1, "reply": 0, "short": 1,
                     "duplicate": 1, "no_id": 0}
    without_replies, _ = tweets.load_csv(path, "musk", "elonmusk", include_replies=False)
    assert [s.id for s in without_replies] == ["musk-x-111"]


def test_load_posts_csv_zenodo_format(tmp_path):
    # Format of the Zenodo dataset: quoted ids, day-month-year dates, and
    # "amp;" left over from a broken "&amp;".
    path = tmp_path / "zenodo.csv"
    path.write_text(
        "text,target,characters,type,created_at,tweet_id\n"
        "\"Got to regulate AI/robotics like we do food, drugs, aircraft amp; cars.\","
        "elonmusk,71,Tweet,23-01-25 17:49,'1882440483512946725'\n"
        "\"Tesla has the potential to be number one by a large margin, I think\","
        "someone,66,Replies to,4-6-10 9:05,'15434727182'\n",
        encoding="utf-8")
    segments, stats = tweets.load_csv(path, "musk", "elonmusk")
    assert stats["kept"] == 2
    assert segments[0].id == "musk-x-1882440483512946725"
    assert segments[0].url == "https://x.com/elonmusk/status/1882440483512946725"
    assert segments[0].date == "2025-01-23"
    assert segments[0].text.endswith("aircraft & cars.")
    assert segments[1].date == "2010-06-04"
    # A rounded id cannot be used: the post gets a stable id from its text
    # and a search link limited to the author, the wording and the day.
    path.write_text(
        "text,type,created_at,tweet_id\n"
        "\"AI will be smarter than any single human by the end of next year, I think.\","
        "Tweet,13-03-24 10:00,1.77E+18\n", encoding="utf-8")
    lost, stats = tweets.load_csv(path, "musk", "elonmusk")
    assert stats["no_id"] == 1 and lost[0].id.startswith("musk-x-t")
    assert lost[0].id == tweets.load_csv(path, "musk", "elonmusk")[0][0].id
    assert lost[0].url == (
        "https://x.com/search?f=live&q=from%3Aelonmusk%20%22AI%20will%20be%20smarter"
        "%20than%20any%20single%20human%22%20since%3A2024-03-13%20until%3A2024-03-14")
    assert tweets.iso_date("2024-03-13T10:00:00Z") == "2024-03-13"
    assert tweets.iso_date("not a date") == ""
