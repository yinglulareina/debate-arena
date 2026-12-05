# Decisions

Each entry: what we decided, why, and what we gave up.

## D1. Continuous debate with a moderator instead of a fixed 6-turn debate
The proposal described a 6-turn debate. A short fixed debate looks like a
summary card. We changed to a loop that continues until the chosen number of
questions is reached or the sources run out. A generated moderator asks the
questions and hands over. Moderator text is labeled and is not sent to the
detector; speaker text only uses retrieved segments.

## D2. The second speaker is retrieved with the first speaker's statement
The two people never answered each other. To make the second turn respond to
the first, the retrieval query for the second speaker is the question plus
the first speaker's turn. Cost: the query is longer and less focused.

## D3. Speakers: Elon Musk and Yann LeCun, topics limited to AI and technology
Both have many hours of public interviews and clear, opposing positions on
AI. We keep all substantial posts in the database (the project requires at
least 10k entries) and limit the topic through the preset questions instead
of deleting data.

## D4. Data sources
- Official Lex Fridman transcripts: they have speaker labels and timestamps
  that link to the video second, which is exactly what a citation needs.
- Public dataset of Musk's posts (Zenodo 14836471, CC BY 4.0).
- Posts shorter than 50 characters or 8 words are dropped (mostly reactions).
  Reposts are dropped. Replies are kept because long replies often contain
  real opinions; this can be switched off in `tweets.load_csv`.
- Interviews without speaker labels (YouTube captions of two-person
  conversations) are not used yet: we cannot tell who is speaking.

## D5. Segment size: at most 170 words (about one minute)
Short enough that five segments fit into the detector input, long enough to
contain a full thought. Long answers are split at sentence boundaries. The
transcript only has a timestamp at the start of each turn, so the start time
inside a long turn is estimated from the word position.

## D6. One Chroma collection per speaker; we compute embeddings ourselves
A search for one speaker can never return the other speaker's words.
Embeddings are computed in `app/embed.py` and passed to Chroma, so the
embedding model is defined in one place. Model: all-MiniLM-L6-v2 (small and
fast; can be changed with `EMBED_MODEL`).

## D7. Abstain instead of forcing an answer
If no segment reaches `MIN_SIMILARITY` (default 0.30), or the LLM answers
"NOT ADDRESSED", the UI shows that the speaker has not addressed the topic.
The threshold still has to be tuned on real data.

## D8. Plain sentences with [n] markers, not JSON output
The LLM writes normal sentences that end with citation markers. This can be
streamed and split sentence by sentence; JSON from a small model is often
invalid and cannot be shown until it is complete.

## D9. First-person speaker turns
Turns are written in the first person because the source material is first
person and it reads like a debate. To avoid presenting generated text as a
quotation, the UI states that the text is written by a language model from
the cited passages, every sentence has a source link, and unsupported text
is highlighted. To review with the team: switch to third person if this is
considered too risky.

## D10. Two generation modes
"strict" (close to the original wording, temperature 0.2) and "rewrite"
(free debate style, temperature 0.8). Comparing the detector's flag rate in
the two modes is one of the planned experiments.

## D11. Detector: ModernBERT-base, checked sentence by sentence, shown later
The detector receives one sentence and all retrieved segments (cited ones
first). Checking runs in a background thread; the sentence is displayed
first and coloured when the verdict arrives. The UI treats the sentence as
the unit and uses word highlights as a hint, because span boundaries are
less reliable than the sentence-level decision.

## D12. Sensitivity slider in the UI
The server asks the detector for spans above a low threshold (0.3) and the
page hides spans below the slider value. Default slider value 0.5; this
should be set to the tuned threshold when the trained model is delivered.

## D13. React + FastAPI instead of Streamlit
Streamlit reruns the script on every interaction, which makes "show now,
colour later" and an embedded player that jumps to a timestamp awkward. The
React build is served by FastAPI as static files, so there is still one app
container.

## D14. Deployment
The course requires locally served LLMs and a public endpoint. Plan: GCP VM
with a T4 or L4 GPU, Ollama and the app in Docker. Fallbacks: CPU VM with a
smaller model; the laptop behind a tunnel.

## D15. One debate at a time
There is one LLM, so the server runs one debate at a time (a lock). A second
request waits. Closing the page stops the running debate. Scaling path: one
Ollama instance per worker, detector as its own service.

## D16. Sample mode
`DEBATE_FAKE=1` runs the whole app with invented speakers, a scripted text
generator and the stub detector. It is used for tests and frontend work and
never shows real names with invented statements.

## D17. Data source changed to all official Lex Fridman transcripts (2026-11-29)
This replaces D3 and the post dataset in D4.

The first real data run gave 17,405 entries, but 17,232 were Musk and 173
were LeCun, only about 520 posts were about AI, and 84% of the posts had no
usable id for a direct link. The count met the requirement; distribution
and quality did not.

New source: every Lex Fridman episode that has an official transcript (125
episodes found). All of them have speaker labels and timestamp links, and
the parser already works on them. Every guest becomes a speaker, so the app
lets the user pick any two guests. Entries are spread over many speakers and
every entry has a direct link to the video second.

What we gave up: depth per person (a guest has only the hours they spent on
the show, so a debate lasts a few rounds, not indefinitely), and posts on X
as a main source. Posts with a real id can still be added with
`build_segments.py --with-posts`.

The default pair in the UI stays Elon Musk and Yann LeCun
(`default_pair` in `config/sources.json`).

## D18. Speakers with little material are not offered
A guest needs at least 40 entries (`MIN_SPEAKER_ENTRIES`) to appear in the
speaker list, so that a debate can run for several rounds.

## D19. Topic suggestions from episode chapter titles (2026-11-29)
With many guests, a topic only works if both speakers talked about it. The
transcript pages divide each episode into chapters with titles written by
the podcast team. For a chosen pair, the local LLM reads both title lists,
picks titles that are about the same subject and writes a short neutral
question for each pair. A line of its answer is accepted only if both
titles exist in the real lists, so the model cannot invent a topic.
If the LLM is busy or returns nothing usable, titles are paired by embedding
similarity with a high threshold (0.6) and shown as they are.

The model's matches are checked with a real search. For each question we
take the three best segments of each speaker; the mean similarity of the
weaker side is the topic's "support". Topics under 0.35 are dropped and the
rest are sorted by support, so the first suggestion is the one with the most
material on both sides. On the laptop this takes about 4 seconds per pair;
the default pair is computed at start-up and all results are cached.

Measured on real data (2026-11-29): Musk and LeCun get three topics (open
source 0.58, merging with AI 0.54, robots 0.45). About half of the model's
title pairs are loose ("Memory & privacy" with "AI hallucination"), but the
questions themselves are usable and the support check removes the ones
without material.

Four embedding-only versions were tried on real data and rejected:
1. Cosine similarity of mean chapter embeddings: all chapters about AI look
   alike ("Merging with AI" was matched with "Llama 3").
2. The same after subtracting the common component, plus title similarity:
   the content part became close to zero even for two chapters both called
   "AGI".
3. Nearest segments of the other speaker to a chapter's mean embedding:
   scores did not separate good from bad topics.
4. Title embeddings alone: correct above about 0.65 ("AGI"/"AGI", "Scaling
   laws"/"AI scaling laws") but below that it pairs titles that only share
   the word "AI", and it misses pairs with different wording. For Musk and
   LeCun it found one usable topic.
Matching short titles by meaning is a language task, which is why the final
version gives it to the LLM and keeps version 4 only as a fallback.

## D20. Response to the instructor's proposal feedback (2026-11-30)
The proposal was accepted with three notes. What we do about each:

1. "RAGTruth is summarization and QA; conversational transcripts introduce
   token alignment noise for a sequence tagger. Make sure the 150-200
   sentence validation set is annotated well."
   - The in-domain set goes back to 150-200 sentences (we had cut it to
     about 100). 170 real sentences with evidence are already exported.
   - Both of us label every sentence with the written guide
     (`docs/LABELING.md`), we report agreement, then resolve differences.
   - Alignment rules for the detector are written down in
     `docs/INTERFACE.md` (section 4): offset mapping, whole-word spans.
   - The report shows the drop from RAGTruth test to the in-domain set; this
     is the number that answers the note.
   - The backbone changed from DeBERTa-v3 to ModernBERT (D11). The report
     must state this and why (five segments do not fit into 512 tokens).

2. "Watch GPU inference time per sentence so the full debate stays under
   the 30 second target."
   - Every debate is now timed: total time, time to the first sentence, and
     detector time per sentence. The numbers are shown at the end of the
     debate and appended to `data/latency.jsonl` for the report.
   - The 30 second target in the proposal was for a 6-turn debate. The
     default is now 3 questions = 6 speaker turns, so the measured number
     can be compared with the target directly.
   - The detector runs in the background and does not delay generation, so
     the total is dominated by the LLM. Levers if we are over the target:
     shorter turns, a template instead of the generated hand-over line.

3. "The front end should map the quotes back to the exact file so we can
   verify easily."
   - Each citation already opened the video at the cited second. The source
     panel now also has a link to the transcript page that scrolls to and
     highlights the passage, and shows the database entry id and the raw
     file the entry was built from (`data/raw/lex/<episode>.html`).

## D21. NLI baseline detector, labeling tool and evaluation scripts (2026-12-03)
- `detector/detector_nli.py` is the sentence-level NLI baseline promised in
  the proposal. It uses a public pretrained NLI model without any training
  by us: each retrieved segment is the premise, the generated sentence is
  the hypothesis, and the unsupported score is 1 - max P(entailment). For a
  rough location it checks the clauses of an unsupported sentence one by
  one. It follows the same interface as the trained detector.
- It has a second role: if the trained detector is not ready for the demo,
  the app can run with `DETECTOR_MODULE=detector.detector_nli` and still
  show real verdicts. In that case the report and the presentation must say
  clearly that the demo uses the pretrained baseline, not our own model.
- `scripts/label.py` is a local page for labeling spans with the mouse. Each
  annotator writes an own file, so we label independently.
- `scripts/label_agreement.py` reports agreement and lists differences;
  `scripts/eval_detector.py` scores any detector on the labeled set
  (sentence level and word level, per generation mode, by threshold, with
  time per sentence). These produce the numbers for the evaluation section.

## D22. Three interface changes for the demonstration (2026-12-03)
The live demo is about one minute, so the page has to show two things fast:
a sentence is caught as unsupported, and a supported sentence can be checked.
- Selecting a citation highlights the part of the source passage that is
  closest in wording to that sentence (`frontend/src/match.js`). This is a
  plain word-overlap aid for the reader, separate from the detector; when
  nothing is close, the page says that the sentence may rephrase the passage
  or go beyond it.
- A flagged span shows a readable note on hover or keyboard focus instead
  of the browser's small default tooltip.
- "Run the demo debate" starts a configured pair, topic and mode with one
  click (`demo` in `config/sources.json`). The demo uses rewrite mode,
  because that is where unsupported text is most likely to appear.

## D23. Stage layout with portraits (2026-12-03)
The page went through three looks in one evening: light chat bubbles, a
black terminal look (rejected: it read like a code editor), and the current
one, a black broadcast stage. The lesson was that changing colours did not
help while the page was still a column of chat bubbles; the structure had
to change.
- The page fills the window. On top is the stage: a portrait of each
  speaker and, between them, the sentence being said right now in large
  type with a stamp, "Verified" or "Unsupported". Large type and one focus
  at a time suit a one-minute demo on a projector.
- Below the stage is the record, an annotated transcript without bubbles.
  Selecting a sentence there puts it on the stage and opens its source.
- A strip of numbers shows sentences, checked, flagged, total time, time to
  the first sentence and detector time per sentence.

## D24. Portraits from episode thumbnails (2026-12-03)
- A speaker's portrait is the thumbnail of an episode in which the speaker
  was the only guest (`portrait_videos` in `app/ingest/segment.py`). The
  thumbnails have one style: black background, the guest's face on the
  right, text on the left. The page shows the right part only, in grey with
  a colour wash, so no image editing is needed.
- Checked by eye on all 139 offered speakers: 108 have an own episode with
  a portrait thumbnail; 3 more are set by hand in `portraits` of
  `config/sources.json` (multi-guest episodes whose thumbnail shows only
  them); 28 guests of panel episodes get initials.
- No image file is stored in the repository. The page loads the thumbnails
  from YouTube, the same way it embeds the cited video.
- We use real photos only as still portraits next to a statement that the
  text is written by a language model and is not a quotation. We decided
  against animated or generated likenesses: a moving face that speaks
  generated words would work against the point of the project.
- Found on the way: the host is labeled "Lex" in one episode and was
  counted as a guest. Fixed (`HOSTS` in `app/ingest/segment.py`).

## D25. Studio look with a short "connecting" sequence (2026-12-04)

- The stage now reads as the studio of a live broadcast with two remote
  guests: each speaker has a feed (portrait in a frame with a signal tag),
  and a strip on top shows an on-air sign, the topic and a running clock.
- When a debate starts, the two feeds connect one after the other (0.8 s
  and 1.4 s). The request to the server is sent at the same moment, so the
  sequence covers the time the server needs for retrieval and the first
  sentence. It does not add waiting time; measured latency is unchanged
  because it is taken on the server.
- The lines shown while connecting are real numbers (passages in the
  database per speaker), not invented progress text.
- The record and the counters stay empty until both feeds are connected,
  so no text appears before the "on air" sign.
- Light on the speaker who has the floor is plain white. Colour keeps its
  meaning: green = verified, red = unsupported, blue = selected or link.

## D26. Detector training data from RAGTruth (2026-12-04)
`scripts/prepare_ragtruth.py` turns RAGTruth into training records;
`detector/align.py` builds the model input and token labels and is shared
by training and `detector.py`, so both use the same rules.

- Only the QA and Summary tasks are used. Data2txt sources are JSON records
  of restaurant data, far from spoken podcast evidence. Cost: fewer
  hallucinated examples.
- Only responses with `quality == "good"` are used. RAGTruth marks 144
  incorrect refusals ("Unable to answer based on given passages.", all
  labelled supported) and 29 truncated answers (the last sentence is cut
  off). Neither looks like a sentence the app produces. This removes 570
  sentences.
- Responses are split into sentences, because the app sends one sentence at
  a time. Each sentence keeps the full source as its evidence, and the
  response-level spans are clipped to the sentence. Median sentence length
  is 18 words, inside the app's range of about 15-40.
- All four hallucination types become label 1 (LABELING.md, section 2).
  A word is 1 if any annotated span overlaps it, so labels cover whole
  words. All subword tokens of a word get the word's label; evidence and
  special tokens get -100. ModernBERT offsets include the space before a
  word, so token labels are taken from the non-space characters only.
- Validation is 10% of the RAGTruth train split, split by `source_id` so
  that answers about the same article are not in both train and val. The
  RAGTruth test split is our test set.
- Pairs longer than 1024 tokens are skipped instead of cut. Cutting the
  evidence could remove the passage that supports the sentence and turn a
  supported sentence into a false positive. 1024 also covers the typical
  app input (about 750 tokens) and keeps training fast. Cost: about 14% of
  all sentences, all of them from Summary (30% of Summary sentences are
  dropped, no QA sentence is). The remaining 44,709 training sentences are
  enough for 2-3 epochs.

| Split | Sentences | With spans | Fit in 1024 tokens |
|---|---|---|---|
| train | 51,788 | 4,849 (9.4%) | 44,709 |
| val | 5,865 | 491 (8.4%) | 5,175 |
| test | 9,835 | 621 (6.3%) | 8,346 |

## D27. Second annotator used a different labeling tool (2026-12-05)
Yongxuan labelled with `scripts/label_tool.py` instead of `scripts/label.py`.
Both write the same file format and both snap spans to whole words, so
`label_agreement.py` reads either file. The difference: `label_tool.py`
also highlights, in the evidence, words that appear in the sentence and
passages with a similar meaning (all-MiniLM-L6-v2). These are search aids,
not labels, but they may make an annotator find support faster and mark
fewer words. To report with the agreement numbers.
