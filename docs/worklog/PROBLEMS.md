# Problems and open questions

## Open

### P1. Parsers are not yet verified on real files
The Lex Fridman parser was written from the page structure we could see
(speaker name, timestamp link `youtube.com/watch?v=ID&t=SECONDS`, text) and
tested on small hand-made pages, including a fallback for a different
layout. The Zenodo CSV column names are detected by a list of common names.
Both must be checked on the real downloads: `scripts/build_segments.py`
prints the turns per speaker label and the kept/dropped counts for posts.

### P2. Not enough material for Yann LeCun
Only one official Lex Fridman transcript exists for him (#416). The earlier
episodes (#36, #258) have no transcript page. Musk has two official
transcripts plus about 18k long posts. Options, cheapest first:
1. Single-speaker talks on YouTube (captions need no speaker labels). Add
   video ids to `youtube_talks` in `config/sources.json`.
2. His posts through the X API (`scripts/fetch_x_posts.py`, about $0.005 per
   post; 3,000 posts is about $15).
3. Two-person interviews with captions, using the LLM to label which caption
   blocks are the guest. Not built.

### P3. Does the data reach 10k entries?
Expected yes because of the post dataset, but the number depends on how many
posts survive the length filter. `build_segments.py` prints the total and
OK / BELOW REQUIREMENT.

### P4. Out-of-context pairing
Two real statements can be misleading when put next to each other. The
detector cannot see this because every word is supported. Covered only by
human rating.

### P5. Posts lack context
A reply can be unclear without the post it answers. We keep long replies for
now; if retrieval quality suffers, drop them.

### P6. Docker build and GPU deployment are untested
The Dockerfile and compose files have not been built yet. The pinned PyTorch
uses CUDA 13, so the GCP image needs a recent NVIDIA driver.

### P7. Prompts are untested with the real LLM
Citation format, sentence length and "NOT ADDRESSED" behaviour were only
tested with scripted text. Llama may ignore the citation rule sometimes;
sentences without a marker are then checked against all retrieved segments.

### P8. Most post ids in the dataset are rounded (found 2026-11-29)
In the Zenodo CSV files most ids were saved as "1.83E+18" (a spreadsheet
rounded them). Of 16,994 posts kept after filtering, 2,668 have a real id
(all from 2024-2025) and get a direct link; 14,326 get a link to an X search
for the author, the first words and the day. A search link needs an X login
and is weaker evidence than a direct link. Options: (1) keep as is,
(2) find a dataset with intact ids and join on the text, (3) prefer posts
with direct links when choosing evidence.

### P9. Topics must fit the chosen pair (2026-11-29)
With many guests (scientists, historians, politicians), a preset AI question
does not fit every pair. The debate then ends early with "not addressed".
Idea: suggest topics per pair from what both speakers talk about.
Implemented, see D19; the similarity threshold (0.35) is not tuned yet.

## Solved

### S7. Topic suggestions differed between machines (2026-12-05)
`tests/test_debate.py::test_topic_suggestions` failed on one team member's
machine and passed on the other. In the sample data "Open models" is
exactly as similar to "Open research" as to "World models" (0.5), and the
tie was broken by `np.argsort`, which does not define an order for equal
values; the order also depended on how the database returned the segments.
In the real app the same pair could therefore get different suggestions on
different machines. Fix: chapter titles with equal counts are sorted by
title, similarity scores are rounded to 4 decimals and ties are broken by
title position, the final list is sorted by (support, titles), and the LLM
call for topics uses temperature 0. A new test checks that the result does
not change when the segments are added in reverse order.

### S6. Data distribution and quality (2026-11-29)
P2 (too little LeCun material) and P8 (rounded post ids) came from relying
on one post dataset for volume. Solved by changing the source, see D17.
P2 remains true for single speakers in a weaker form: depth per guest is
limited to their episodes.

### S5. Post dataset format (2026-11-29)
The real CSV uses quoted ids ('1882...'), dates as day-month-year
("23-01-25 17:49") and contains "amp;" where "&amp;" was broken. The loader
now handles all three. Result: 16,994 posts kept, every post has a date.

### S4. The post dataset download found no files (2026-11-29)
Zenodo record 15062791 (version 2) contains only the PDF report. The two
CSV files are attached to the first version, record 14836471. The source
list now points to that record.

### S3. Transcript parser returned 0 turns on the real pages (2026-11-29)
The page writes the "&" in the timestamp link as `&#038;`, and the parser
only accepted `&amp;` or `&`. After the fix the three pages give 394, 549
and 1772 turns, and 173 (LeCun), 147 and 91 (Musk) segments. The Neuralink
episode has five other speakers; only Musk's turns are kept.

### S1. Sentence splitter cut too early while streaming
With "model. [2] They", the splitter saw "model. [" and treated "[" as the
start of the next sentence. Fix: a sentence boundary is only accepted when
the next character is not "[".

### S2. Hosted LLM APIs are not allowed
The first deployment idea used a hosted Llama API. The project page requires
LLMs to be served locally, so the plan changed to Ollama on the GCP VM.
