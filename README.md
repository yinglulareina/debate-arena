# Debate Arena

CS 6120 Final Project. Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx).

Pick two public figures and a topic. The app builds a live debate from what
each person actually said in podcasts and posts, links every sentence to its
source, and checks each sentence with a hallucination detector that we
trained ourselves.

## Repository layout

| Path | Content |
|---|---|
| `detector/` | Hallucination detector (currently a stub with the final interface) |
| `docs/INTERFACE.md` | Contract between the app and the detector |
| `docs/LABELING.md` | Definition of a hallucination and labeling rules |
| `tests/` | Contract tests for the detector |
| `requirements*.txt` | Pinned library versions (Python 3.13) |

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements-app.txt     # app side
# or: pip install -r requirements-train.txt   # training side
pytest tests/test_contract.py
```

Full setup and run instructions will be added as the system is built.
