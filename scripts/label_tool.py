"""
CS 6120 Final Project - Debate Arena
Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)

Small local web tool for labeling eval/samples.jsonl (docs/LABELING.md).

Click the words of the sentence that the evidence does not support. Spans
are always whole words, with surrounding punctuation trimmed. Every change
is saved at once to eval/labels_<annotator>.jsonl, so the tool can be
closed and reopened at any time. Each of us labels into our own file;
scripts for agreement and merging read these files (step 7).

Two search aids are shown in the evidence; neither is a label:
- yellow: words that also appear in the sentence
- green: evidence passages with a similar meaning to the sentence or one of
  its clauses (all-MiniLM-L6-v2, the app's retrieval model). Similar is not
  the same as supported: a contradiction is also "similar". Needs
  sentence-transformers (requirements-app.txt); without it only yellow is
  shown.

Usage:
    python scripts/label_tool.py --annotator yongxuan
then open http://localhost:8765
"""

import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "eval" / "samples.jsonl"
WORD_RE = re.compile(r"\S+")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIM_WEAK, SIM_STRONG, SIM_MAX_PASSAGES = 0.5, 0.65, 4
lock = threading.Lock()


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def words_of(sentence):
    return [(m.start(), m.end()) for m in WORD_RE.finditer(sentence)]


def trim(sentence, start, end):
    """Drop punctuation at the edges of a span ("(GPT-5," -> "GPT-5")."""
    while start < end and not sentence[start].isalnum():
        start += 1
    while end > start and not sentence[end - 1].isalnum():
        end -= 1
    return start, end


def spans_from_words(sentence, selected):
    """Merge runs of neighbouring selected words into character spans."""
    words = words_of(sentence)
    spans, run = [], None
    for i, (start, end) in enumerate(words):
        if i in selected:
            run = [run[0], end] if run else [start, end]
        elif run:
            spans.append(run)
            run = None
    if run:
        spans.append(run)
    out = []
    for start, end in spans:
        start, end = trim(sentence, start, end)
        if start < end:
            out.append({"start": start, "end": end})
    return out


def passages(text):
    """Cut evidence into sentence-sized passages that cover it exactly.

    Spoken transcripts have long run-on sentences, so sentences over 30
    words are cut again after commas.
    """
    cuts = [0]
    for m in re.finditer(r"[.!?\u2026]+\s+", text):
        cuts.append(m.end())
    cuts.append(len(text))
    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        if len(text[a:b].split()) <= 30:
            pieces.append((a, b))
            continue
        last = a
        for m in re.finditer(r",\s+", text[a:b]):
            cut = a + m.end()
            if len(text[last:cut].split()) >= 15:
                pieces.append((last, cut))
                last = cut
        pieces.append((last, b))
    return [(a, b) for a, b in pieces if a < b]


def clauses(sentence):
    """The sentence itself plus its clauses (split at commas and joiners)."""
    parts = re.split(r",\s+|\s+(?:and|but|because|which|while|so)\s+", sentence)
    parts = [p.strip() for p in parts if len(p.split()) >= 3]
    return [sentence] + [p for p in parts if p != sentence]


def content_words(text):
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) >= 4}


class Similarity:
    """Find evidence passages with a meaning close to the sentence."""

    def __init__(self):
        self.model, self.cache, self.error = None, {}, None

    def __call__(self, sample):
        if sample["id"] in self.cache:
            return self.cache[sample["id"]]
        if self.model is None and self.error is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBED_MODEL)
            except Exception as exc:  # not installed or no download
                self.error = str(exc)
        pieces = [[k, a, b] for k, e in enumerate(sample["evidence"]) for a, b in passages(e)]
        scores = [None] * len(pieces)
        best_clause = [None] * len(pieces)
        if self.model is not None:
            qs = clauses(sample["sentence"])
            texts = [sample["evidence"][k][a:b].strip() for k, a, b in pieces]
            vec = self.model.encode(qs + texts, normalize_embeddings=True,
                                    show_progress_bar=False)
            sim = vec[len(qs):] @ vec[:len(qs)].T  # passages x clauses
            top = sorted(range(len(pieces)), key=lambda i: -sim[i].max())[:SIM_MAX_PASSAGES]
            for i in top:
                if sim[i].max() >= SIM_WEAK:
                    scores[i] = round(float(sim[i].max()), 2)
                    # Point at the clause, not the whole sentence, when a
                    # clause matches almost as well: that is more useful.
                    # A clause loses context, so it scores lower than the
                    # whole sentence; near ties go to the clause sharing
                    # more words with the passage.
                    j = int(sim[i].argmax())
                    if j == 0 and len(qs) > 1:
                        top_clause = sim[i][1:].max()
                        if top_clause >= max(SIM_WEAK, sim[i][0] - 0.15):
                            near = [k for k in range(1, len(qs)) if sim[i][k] >= top_clause - 0.03]
                            j = max(near, key=lambda k: len(content_words(qs[k]) & content_words(texts[i])))
                    best_clause[i] = qs[j]
        out = []
        for k, e in enumerate(sample["evidence"]):
            out.append([{"text": e[a:b], "score": scores[i], "clause": best_clause[i]}
                        for i, (kk, a, b) in enumerate(pieces) if kk == k])
        result = {"evidence": out, "error": self.error}
        self.cache[sample["id"]] = result
        return result


def words_from_spans(sentence, spans):
    return [i for i, (a, b) in enumerate(words_of(sentence))
            if any(s["start"] < b and s["end"] > a for s in spans)]


class Store:
    def __init__(self, annotator):
        self.annotator = annotator
        self.path = ROOT / "eval" / f"labels_{annotator}.jsonl"
        self.samples = load_jsonl(SAMPLES)
        self.labels = {r["id"]: r for r in load_jsonl(self.path)}
        self.similarity = Similarity()

    def sim(self, sample_id):
        return self.similarity(next(s for s in self.samples if s["id"] == sample_id))

    def save(self, sample_id, selected, note):
        sample = next(s for s in self.samples if s["id"] == sample_id)
        record = dict(sample)
        record["spans"] = spans_from_words(sample["sentence"], set(selected))
        record["annotator"] = self.annotator
        record["note"] = note
        with lock:
            self.labels[sample_id] = record
            # Keep the order of samples.jsonl; write to a temp file first so
            # a crash never leaves a half-written labels file.
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for s in self.samples:
                    if s["id"] in self.labels:
                        f.write(json.dumps(self.labels[s["id"]], ensure_ascii=False) + "\n")
            tmp.replace(self.path)
        return record

    def payload(self):
        items = []
        for s in self.samples:
            label = self.labels.get(s["id"])
            items.append({
                "id": s["id"], "speaker": s["speaker"], "mode": s["mode"],
                "topic": s["topic"], "sentence": s["sentence"],
                "words": [s["sentence"][a:b] for a, b in words_of(s["sentence"])],
                "evidence": s["evidence"], "urls": s.get("evidence_urls", []),
                "cited": s.get("cited", 0),
                "done": label is not None,
                "selected": words_from_spans(s["sentence"], label["spans"]) if label else [],
                "spans": label["spans"] if label else [],
                "note": label.get("note", "") if label else "",
            })
        return {"annotator": self.annotator, "file": str(self.path.relative_to(ROOT)),
                "items": items}


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json"):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/data":
                self.send(json.dumps(store.payload(), ensure_ascii=False))
            elif self.path.startswith("/api/sim?id="):
                sample_id = unquote(self.path.split("=", 1)[1])
                with lock:
                    result = store.sim(sample_id)
                self.send(json.dumps(result, ensure_ascii=False))
            else:
                self.send(PAGE.replace("__SIM_STRONG__", str(SIM_STRONG)), "text/html")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            record = store.save(body["id"], body["selected"], body.get("note", ""))
            self.send(json.dumps({"spans": record["spans"]}))

        def log_message(self, *args):
            pass

    return Handler


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Label samples</title>
<style>
body{font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0;color:#1d1d1f;background:#f5f5f7}
header{display:flex;gap:16px;align-items:center;padding:10px 20px;background:#fff;border-bottom:1px solid #ddd;position:sticky;top:0;z-index:2}
header b{font-size:16px}
#bar{flex:1;height:8px;background:#e5e5ea;border-radius:4px;overflow:hidden}
#fill{height:100%;background:#34c759}
main{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px 20px}
.card{background:#fff;border-radius:10px;padding:16px;box-shadow:0 1px 2px rgba(0,0,0,.06)}
.meta{color:#6e6e73;font-size:13px;margin-bottom:8px}
#sentence{font-size:20px;line-height:2.1;user-select:none}
.w{padding:3px 2px;border-radius:4px;cursor:pointer}
.w:hover{background:#e8f0fe}
.w.on{background:#ff6b6b;color:#fff}
#result{margin-top:10px;font-size:14px;color:#6e6e73;min-height:21px}
#result mark{background:#ffd6d6;padding:0 2px}
.ev{border-left:4px solid #d2d2d7;padding:6px 10px;margin:10px 0;white-space:pre-wrap}
.ev.cited{border-color:#0071e3;background:#f0f6ff}
.ev h4{margin:0 0 4px;font-size:12px;color:#6e6e73;font-weight:600}
.ev mark{background:#fff3b0}
.sim1{background:#e3f6e8;border-bottom:2px solid #8fd6a5;border-radius:3px}
.sim2{background:#c4eecf;border-bottom:2px solid #34a853;border-radius:3px}
.legend{font-size:12px;color:#6e6e73;margin-bottom:6px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.legend span.box{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin-right:4px}
.w.hint{text-decoration:underline 3px #34a853;text-underline-offset:5px}
#evidence{max-height:calc(100vh - 120px);overflow:auto}
button{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid #c7c7cc;background:#fff;cursor:pointer}
button.primary{background:#0071e3;color:#fff;border-color:#0071e3}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px;align-items:center}
textarea{width:100%;box-sizing:border-box;font:inherit;margin-top:10px;border-radius:8px;border:1px solid #c7c7cc;padding:6px}
.keys{font-size:12px;color:#6e6e73;margin-top:12px}
kbd{border:1px solid #c7c7cc;border-bottom-width:2px;border-radius:4px;padding:0 4px;font-size:11px;background:#fafafa}
details{margin-top:12px;font-size:13px}
details li{margin:2px 0}
#list{display:flex;flex-wrap:wrap;gap:3px;margin-top:12px}
#list span{width:10px;height:10px;border-radius:2px;background:#e5e5ea;cursor:pointer}
#list span.done{background:#34c759}#list span.bad{background:#ff6b6b}#list span.cur{outline:2px solid #0071e3}
</style></head><body>
<header><b>Labeling</b><span id="who"></span><div id="bar"><div id="fill"></div></div><span id="count"></span></header>
<main>
<div>
 <div class="card">
  <div class="meta" id="meta"></div>
  <div id="sentence"></div>
  <div id="result"></div>
  <textarea id="note" rows="2" placeholder="Note (optional): why, or why unsure. Useful when we compare labels."></textarea>
  <div class="row">
   <button onclick="go(-1)">&larr; Back</button>
   <button onclick="clearAll()">Clear</button>
   <button onclick="selectAll()">Whole sentence</button>
   <button class="primary" onclick="saveNext()">Save &amp; next &rarr;</button>
   <button onclick="jumpTodo()">First unlabeled</button>
  </div>
  <div class="keys"><kbd>click</kbd> toggle word &nbsp; <kbd>shift</kbd>+click select range &nbsp;
   <kbd>Enter</kbd> save &amp; next &nbsp; <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> back / forward &nbsp;
   <kbd>c</kbd> clear &nbsp; <kbd>a</kbd> whole sentence</div>
  <div id="list"></div>
  <details><summary>Labeling rules (docs/LABELING.md)</summary><ul>
   <li><b>Faithfulness, not truth:</b> true in the world but not in the evidence = unsupported.</li>
   <li>Paraphrase of the evidence = supported.</li>
   <li>Added number, date, name, entity, cause or reason = mark that phrase.</li>
   <li>Contradiction = mark the verb and its object, not the whole sentence.</li>
   <li>Stronger claim than the evidence ("never", "always") = mark that phrase.</li>
   <li>Speaker name, reporting verb ("I think", "LeCun says"), filler ("So,") = never marked.</li>
   <li>Whole sentence unsupported = mark everything except speaker name / reporting verb.</li>
   <li>Mark the smallest phrase that makes the sentence unsupported.</li>
   <li>Unsure? "Could a listener who heard only the evidence agree the speaker said this?" Yes = supported.</li>
  </ul></details>
 </div>
</div>
<div class="card" id="evidence"></div>
</main>
<script>
let D, cur = 0, sel = new Set(), last = null, simOn = true, lastSim = null;
const SIM_STRONG = __SIM_STRONG__;
const $ = id => document.getElementById(id);
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const STOP = new Set("that this with have from they their there what which would about could should will just like really think know very more than then them been were into also some because when your only much".split(" "));

async function load(){
  D = await (await fetch("/api/data")).json();
  $("who").textContent = "Annotator: " + D.annotator + "  ·  saving to " + D.file;
  const todo = D.items.findIndex(x => !x.done);
  show(todo < 0 ? 0 : todo);
}
function show(i){
  cur = Math.max(0, Math.min(D.items.length - 1, i));
  const it = D.items[cur];
  sel = new Set(it.selected); last = null;
  $("meta").textContent = `${cur+1}/${D.items.length} · ${it.id} · ${it.mode} · ${it.topic}` + (it.done ? " · labeled" : " · not labeled yet");
  $("sentence").innerHTML = it.words.map((w,k) => `<span class="w" data-k="${k}">${esc(w)}</span>`).join(" ");
  document.querySelectorAll(".w").forEach(el => el.onclick = e => toggle(+el.dataset.k, e.shiftKey));
  $("note").value = it.note;
  // Highlight content words of the sentence in the evidence to help searching.
  renderEvidence(it, null);
  $("evidence").scrollTop = 0;
  paint(); drawList();
  const id = it.id;
  fetch("/api/sim?id=" + encodeURIComponent(id)).then(r => r.json()).then(s => {
    if (D.items[cur].id === id) renderEvidence(it, s);
  });
}
function renderEvidence(it, sim){
  const keys = new Set(it.words.map(w => w.toLowerCase().replace(/[^a-z0-9']/g,"")).filter(w => w.length >= 4 && !STOP.has(w)));
  const mark = t => esc(t).replace(/[A-Za-z0-9']+/g, w => keys.has(w.toLowerCase()) ? `<mark>${w}</mark>` : w);
  const showSim = simOn && sim && !sim.error;
  const body = k => !showSim ? mark(it.evidence[k]) : sim.evidence[k].map(p => p.score === null ? mark(p.text) :
    `<span class="${p.score >= SIM_STRONG ? "sim2" : "sim1"}" data-clause="${esc(p.clause)}" title="similar (${p.score}) to: ${esc(p.clause)}">${mark(p.text)}</span>`).join("");
  const status = !sim ? "finding similar passages…" : sim.error ? "similar-meaning hints unavailable: install sentence-transformers" : "";
  $("evidence").innerHTML = `<div class="legend"><span><span class="box" style="background:#fff3b0"></span>same word</span>` +
    `<span><span class="box" style="background:#c4eecf"></span>similar meaning (strong)</span>` +
    `<span><span class="box" style="background:#e3f6e8"></span>similar meaning</span>` +
    `<label><input type="checkbox" id="simOn" ${simOn ? "checked" : ""} onchange="simOn=this.checked;renderEvidence(D.items[cur], lastSim)"> show similar meaning</label>` +
    `<span>${status}</span></div>` +
    it.evidence.map((e,k) => `<div class="ev ${k < it.cited ? "cited" : ""}"><h4>${k < it.cited ? "CITED · " : ""}Segment ${k+1}` +
    (it.urls[k] ? ` · <a href="${esc(it.urls[k])}" target="_blank">open video</a>` : "") + `</h4>${body(k)}</div>`).join("");
  lastSim = sim;
  // Hovering a green passage underlines the part of the sentence it matches.
  document.querySelectorAll("[data-clause]").forEach(el => {
    el.onmouseenter = () => hint(el.dataset.clause);
    el.onmouseleave = () => hint(null);
  });
}
function hint(clause){
  const it = D.items[cur];
  let on = new Set();
  if (clause){
    const start = it.sentence.indexOf(clause);
    if (start >= 0){
      let pos = 0;
      it.words.forEach((w,k) => { const a = it.sentence.indexOf(w, pos); pos = a + w.length;
        if (a >= start && a < start + clause.length) on.add(k); });
    }
  }
  document.querySelectorAll(".w").forEach(el => el.classList.toggle("hint", on.has(+el.dataset.k)));
}
function toggle(k, range){
  if (range && last !== null){
    const on = !sel.has(k);
    for (let j = Math.min(k,last); j <= Math.max(k,last); j++) on ? sel.add(j) : sel.delete(j);
  } else sel.has(k) ? sel.delete(k) : sel.add(k);
  last = k; paint();
}
function paint(){
  document.querySelectorAll(".w").forEach(el => el.classList.toggle("on", sel.has(+el.dataset.k)));
  const it = D.items[cur];
  $("result").innerHTML = sel.size === 0 ? "No words marked = fully supported" :
    "Unsupported: " + it.words.map((w,k) => sel.has(k) ? `<mark>${esc(w)}</mark>` : esc(w)).join(" ");
  const done = D.items.filter(x => x.done).length;
  $("count").textContent = `${done} / ${D.items.length} labeled`;
  $("fill").style.width = (100 * done / D.items.length) + "%";
}
function drawList(){
  $("list").innerHTML = D.items.map((x,k) => `<span title="${x.id}" class="${x.done ? (x.spans.length ? "bad" : "done") : ""} ${k===cur?"cur":""}" data-k="${k}"></span>`).join("");
  document.querySelectorAll("#list span").forEach(el => el.onclick = () => show(+el.dataset.k));
}
async function save(){
  const it = D.items[cur];
  const r = await fetch("/api/label", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({id: it.id, selected: [...sel], note: $("note").value})});
  const res = await r.json();
  Object.assign(it, {done: true, selected: [...sel], spans: res.spans, note: $("note").value});
}
async function saveNext(){ await save(); show(cur + 1); }
function go(d){ show(cur + d); }
function clearAll(){ sel.clear(); paint(); }
function selectAll(){ D.items[cur].words.forEach((_,k) => sel.add(k)); paint(); }
function jumpTodo(){ const t = D.items.findIndex(x => !x.done); if (t >= 0) show(t); }
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "Enter"){ e.preventDefault(); saveNext(); }
  else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "ArrowRight") go(1);
  else if (e.key === "c") clearAll();
  else if (e.key === "a") selectAll();
});
load();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator", required=True, help="your name, e.g. yongxuan or ying")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    store = Store(args.annotator.strip().lower())
    done = len(store.labels)
    print(f"{len(store.samples)} samples, {done} already labeled in {store.path.relative_to(ROOT)}")
    print(f"Open http://localhost:{args.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store)).serve_forever()


if __name__ == "__main__":
    main()
