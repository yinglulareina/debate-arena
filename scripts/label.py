"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Local web page for labeling the in-domain test set.

    python scripts/label.py --annotator ying
    # then open http://localhost:8010

The page shows one generated sentence and its evidence. Select the words
that the evidence does not support with the mouse; the selection is widened
to whole words and saved as character offsets. Labels are written to
eval/labels_<annotator>.jsonl after every sentence, so the work can be
stopped and continued at any time.

The rules for what counts as unsupported are in docs/LABELING.md.
The server uses only the Python standard library and loads no model.
"""

import argparse
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import ROOT  # noqa: E402
from app.labels import clean_spans, load_jsonl, load_labels, save_label  # noqa: E402

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label sentences</title>
<style>
  :root { --ink:#161a23; --soft:#5b6475; --line:#d5dae3; --page:#eef1f5; --flag:#d81b5a; --tint:#ffd3e0; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--page); color:var(--ink);
         font:16px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width: 1000px; margin: 0 auto; padding: 20px 24px 60px; }
  header { display:flex; justify-content:space-between; align-items:baseline; gap:16px;
           border-bottom:2px solid var(--ink); padding-bottom:10px; }
  h1 { font-size:1.3rem; margin:0; }
  .progress { color:var(--soft); }
  .meta { margin:18px 0 6px; color:var(--soft); font-size:.9rem; }
  #sentence { background:#fff; padding:20px 24px; border-radius:8px; font:1.45rem/1.6 Georgia, serif;
              cursor:text; }
  #sentence mark { background:var(--tint); border-bottom:2px solid var(--flag); color:inherit; cursor:pointer; }
  .hint { color:var(--soft); font-size:.9rem; margin:8px 0 0; }
  .buttons { display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 26px; }
  button { font:inherit; height:40px; padding:0 16px; border-radius:6px; border:1.5px solid var(--ink);
           background:#fff; color:var(--ink); cursor:pointer; }
  button.primary { background:var(--ink); color:#fff; }
  button:disabled { opacity:.4; cursor:not-allowed; }
  button:focus-visible, #sentence:focus-visible { outline:3px solid #4a3aa7; outline-offset:2px; }
  h2 { font-size:1rem; margin:0 0 8px; }
  .evidence { background:#fff; border-radius:8px; padding:14px 18px; margin-bottom:10px;
              border-left:5px solid var(--line); }
  .evidence.cited { border-left-color:#0b6e6e; }
  .evidence .tag { font-size:.8rem; color:var(--soft); }
  .evidence p { margin:4px 0 0; font:1.05rem/1.55 Georgia, serif; }
  details { margin:22px 0; color:var(--soft); } details li { margin:4px 0; }
  .done { background:#fff; padding:24px; border-radius:8px; }
</style></head><body><main>
<header><h1>Label sentences</h1><div class="progress" id="progress"></div></header>
<div id="app"></div>
<details><summary>Rules in short (full version: docs/LABELING.md)</summary><ul>
 <li>Mark words that the evidence does not say, or that say the opposite. Judge against the evidence, not against what is true.</li>
 <li>A paraphrase of the evidence is supported. Do not mark it.</li>
 <li>Added numbers, dates, names, reasons and stronger claims ("never", "always") are unsupported.</li>
 <li>Mark the smallest phrase that makes the sentence unsupported, as whole words.</li>
 <li>If nothing in the evidence supports the sentence, mark the whole sentence.</li>
</ul></details>
</main>
<script>
let items = [], position = 0, spans = [], annotator = "";

function escapeHtml(text) {
  return text.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

// Build the sentence with the selected spans highlighted.
function sentenceHtml(text) {
  let html = "", at = 0;
  spans.forEach((span, i) => {
    html += escapeHtml(text.slice(at, span.start));
    html += `<mark data-index="${i}" title="Click to remove">` + escapeHtml(text.slice(span.start, span.end)) + "</mark>";
    at = span.end;
  });
  return html + escapeHtml(text.slice(at));
}

function render() {
  const labeled = items.filter((item) => item.spans !== null).length;
  document.getElementById("progress").textContent =
    `${annotator}: ${labeled} of ${items.length} labeled`;
  const app = document.getElementById("app");
  if (position >= items.length) {
    app.innerHTML = `<p class="done">All ${items.length} sentences are labeled. ` +
      `Your labels are saved. You can close this page.</p>` +
      `<div class="buttons"><button onclick="go(items.length - 1)">Review the last sentence</button></div>`;
    return;
  }
  const item = items[position];
  const evidence = item.evidence.map((text, i) =>
    `<div class="evidence ${i < item.cited ? "cited" : ""}">` +
    `<span class="tag">Evidence ${i + 1}${i < item.cited ? ", cited by this sentence" : ""}` +
    ` <a href="${item.evidence_urls[i]}" target="_blank" rel="noreferrer">open source</a></span>` +
    `<p>${escapeHtml(text)}</p></div>`).join("");
  app.innerHTML =
    `<div class="meta">Sentence ${position + 1} of ${items.length}, speaker ${escapeHtml(item.speaker)}` +
    `${item.spans !== null ? ", already labeled" : ""}</div>` +
    `<div id="sentence" tabindex="0">${sentenceHtml(item.sentence)}</div>` +
    `<p class="hint">Select unsupported words with the mouse. Click a highlight to remove it.</p>` +
    `<div class="buttons">` +
    `<button class="primary" onclick="save()">Save and next (Enter)</button>` +
    `<button onclick="spans = []; save()">Everything is supported (S)</button>` +
    `<button onclick="spans = []; render()">Clear (C)</button>` +
    `<button onclick="go(position - 1)" ${position === 0 ? "disabled" : ""}>Back (B)</button>` +
    `<button onclick="go(position + 1)">Skip</button></div>` +
    `<h2>Evidence</h2>${evidence}`;
  const box = document.getElementById("sentence");
  box.addEventListener("mouseup", addSelection);
  box.querySelectorAll("mark").forEach((mark) => mark.addEventListener("click", (event) => {
    event.stopPropagation();
    spans.splice(Number(mark.dataset.index), 1);
    render();
  }));
}

// Character offset of a point inside the sentence box.
function offsetOf(box, node, offset) {
  const range = document.createRange();
  range.selectNodeContents(box);
  range.setEnd(node, offset);
  return range.toString().length;
}

async function addSelection() {
  const selection = window.getSelection();
  if (!selection.rangeCount || selection.isCollapsed) return;
  const box = document.getElementById("sentence");
  const range = selection.getRangeAt(0);
  if (!box.contains(range.startContainer) || !box.contains(range.endContainer)) return;
  const start = offsetOf(box, range.startContainer, range.startOffset);
  const end = offsetOf(box, range.endContainer, range.endOffset);
  selection.removeAllRanges();
  // The server widens the selection to whole words and merges overlaps.
  const response = await fetch("/api/clean", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: items[position].id, spans: [...spans, { start, end }] }),
  });
  spans = (await response.json()).spans;
  render();
}

async function save() {
  const item = items[position];
  const response = await fetch("/api/label", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: item.id, spans }),
  });
  if (!response.ok) { alertBar("Could not save. Is the labeling script still running?"); return; }
  item.spans = (await response.json()).spans;
  go(position + 1);
}

function alertBar(text) {
  document.getElementById("progress").textContent = text;
}

function go(next) {
  position = Math.max(0, Math.min(items.length, next));
  spans = position < items.length && items[position].spans ? items[position].spans.slice() : [];
  render();
  window.scrollTo(0, 0);
}

document.addEventListener("keydown", (event) => {
  if (position >= items.length || event.metaKey || event.ctrlKey) return;
  if (event.key === "Enter") { event.preventDefault(); save(); }
  else if (event.key === "s" || event.key === "S") { spans = []; save(); }
  else if (event.key === "c" || event.key === "C") { spans = []; render(); }
  else if (event.key === "b" || event.key === "B") { go(position - 1); }
});

fetch("/api/items").then((response) => response.json()).then((data) => {
  items = data.items; annotator = data.annotator;
  const firstOpen = items.findIndex((item) => item.spans === null);
  go(firstOpen === -1 ? items.length : firstOpen);
});
</script></body></html>
"""


def build_handler(samples, labels_path, annotator):
    """Create the request handler class for this labeling session."""
    by_id = {sample["id"]: sample for sample in samples}

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/items":
                labels = load_labels(labels_path)
                items = [{"id": s["id"], "speaker": s["speaker"], "sentence": s["sentence"],
                          "evidence": s["evidence"], "evidence_urls": s["evidence_urls"],
                          "cited": s["cited"], "spans": labels.get(s["id"])}
                         for s in samples]
                self.send_json({"items": items, "annotator": annotator})
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            data = self.read_json()
            sample = by_id.get(data.get("id"))
            if sample is None:
                self.send_json({"error": "unknown sentence id"}, 400)
                return
            spans = clean_spans(sample["sentence"], data.get("spans", []))
            if self.path == "/api/clean":
                self.send_json({"spans": spans})
            elif self.path == "/api/label":
                count = save_label(labels_path, sample["id"], spans, annotator)
                self.send_json({"spans": spans, "labeled": count})
            else:
                self.send_json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass   # keep the terminal quiet

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator", required=True,
                        help="your name; labels go to eval/labels_<name>.jsonl")
    parser.add_argument("--samples", default=str(ROOT / "eval" / "samples.jsonl"))
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    samples = load_jsonl(args.samples)
    if not samples:
        sys.exit(f"No samples in {args.samples}. Run scripts/export_samples.py first.")
    # Fixed shuffle: both annotators see the same order, and the two
    # generation modes and the speakers are mixed.
    random.Random(6120).shuffle(samples)

    name = "".join(c for c in args.annotator.lower() if c.isalnum()) or "annotator"
    labels_path = Path(args.samples).parent / f"labels_{name}.jsonl"
    done = len(load_labels(labels_path))
    print(f"{len(samples)} sentences, {done} already labeled by {name}")
    print(f"Labels are saved to {labels_path}")
    print(f"Open http://localhost:{args.port}   (Ctrl+C to stop)")

    # Only reachable from this computer.
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 build_handler(samples, labels_path, name))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Your labels are saved.")


if __name__ == "__main__":
    main()
