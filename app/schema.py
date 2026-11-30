"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

The Segment record. One segment is one row of the database: about one minute
of speech from a podcast or talk, or one post on X.
"""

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
