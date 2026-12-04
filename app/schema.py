"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

The Segment record. One segment is one row of the database: about one minute
of speech from a podcast or talk, or one post on X.
"""

import urllib.parse
from dataclasses import asdict, dataclass


@dataclass
class Segment:
    id: str                 # unique, e.g. "lecun-lex-5t1vTLU7s40-0012"
    speaker: str            # speaker key, e.g. "lecun"
    source_type: str        # "podcast", "talk" or "tweet"
    title: str              # episode title, talk title, or "Post on X"
    url: str                # link to the source (video or post)
    text: str               # what the speaker said
    start_sec: float = -1   # start time in the video, -1 for posts
    end_sec: float = -1     # end time in the video, -1 for posts
    video_id: str = ""      # YouTube id, empty for posts
    date: str = ""          # ISO date if known
    question: str = ""      # interviewer question before this segment
    chapter: str = ""       # chapter title of the episode, if there is one

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in names})

    def metadata(self):
        """Fields stored next to the vector (everything except the text)."""
        d = self.to_dict()
        d.pop("text")
        d.pop("id")
        return d

    def citation_url(self):
        """Link that opens the source at the right position."""
        if self.video_id and self.start_sec >= 0:
            return f"https://www.youtube.com/watch?v={self.video_id}&t={int(self.start_sec)}s"
        return self.url

    def passage_url(self):
        """
        Link to the transcript page that scrolls to this passage and
        highlights it. It uses a URL text fragment ("#:~:text=...") with the
        first words of the passage, which current browsers support.
        Returns "" for entries that do not come from a transcript page.
        """
        if self.source_type != "podcast" or not self.url:
            return ""
        start = " ".join(self.text.split()[:8])
        # In a text fragment "-" separates parts, so it must be encoded too.
        encoded = urllib.parse.quote(start, safe="").replace("-", "%2D")
        return f"{self.url}#:~:text={encoded}"

    def source_file(self):
        """Path of the raw file this entry was built from, inside data/raw/."""
        if self.source_type == "podcast" and self.url:
            return f"lex/{self.url.rstrip('/').split('/')[-1]}.html"
        if self.source_type == "talk" and self.video_id:
            return f"youtube/{self.video_id}.json"
        return ""
