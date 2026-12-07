// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// The page is laid out like the studio of a live broadcast with two remote
// guests:
//   - a control bar with only the main choices: the two speakers, the
//     topic and the start button. Topic suggestions sit under it until the
//     debate starts; the two settings that are rarely changed open with
//     the "Options" button.
//   - the stage: one "feed" per speaker and, between them, the sentence
//     that is being said right now in large type; words the detector did
//     not find in the sources are marked red. When a debate starts
//     the two feeds are "connected" one after the other; this short
//     sequence runs while the server retrieves and generates the first
//     turn, so it does not add waiting time.
//   - the record: everything said so far, as an annotated transcript
//   - the source panel: the video and passage behind a citation
// A sentence appears dim as soon as it is generated and turns bright once
// the hallucination detector has checked it. Parts the detector could not
// find in the sources are marked in red. Colour carries meaning only:
// green = verified, red = unsupported, blue = speaking or selected.

import React, { useEffect, useMemo, useRef, useState } from "react";
import { useDebate } from "./useDebate.js";
import { closestPassagePart } from "./match.js";

const MODE_LABELS = {
  strict: "Close to the original wording",
  rewrite: "Free rewrite",
};

const END_MESSAGES = {
  max_rounds: "The debate reached the number of questions you chose.",
  no_more_material: "The debate ended: the sources have nothing more on this topic.",
  no_more_questions: "The debate ended: no further question has material from both speakers.",
  stopped: "You ended the debate. Start a new one at any time.",
};

const STATUS_LABELS = { idle: "ready", running: "live", ended: "done", error: "error" };

// Delay in milliseconds before each feed shows as connected.
const CONNECT_AFTER = { a: 800, b: 1400 };

const LINK_LABELS = { standby: "Standby", connecting: "Connecting", connected: "Connected" };

// Elapsed time as a broadcast timecode, e.g. 00:24.
function timecode(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function formatTime(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rest = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${rest}` : `${m}:${rest}`;
}

// "Guest: long title | Lex Fridman Podcast #416" -> "Lex Fridman Podcast #416"
function shortTitle(title) {
  const match = title.match(/Lex Fridman Podcast #\d+/);
  if (match) return match[0];
  return title.length > 48 ? `${title.slice(0, 46)}...` : title;
}

function sourceLabel(item) {
  const where = item.start_sec >= 0 ? ` at ${formatTime(item.start_sec)}` : item.date ? `, ${item.date}` : "";
  return `${item.source_type === "tweet" ? "Post" : shortTitle(item.title)}${where}`;
}

// Cut a sentence into plain and flagged parts using the detector spans.
// Spans below the sensitivity chosen in the UI are ignored.
function splitBySpans(text, spans, minScore) {
  const active = (spans || []).filter((span) => span.score >= minScore);
  const parts = [];
  let position = 0;
  for (const span of active) {
    if (span.start > position) parts.push({ text: text.slice(position, span.start) });
    parts.push({ text: text.slice(span.start, span.end), score: span.score });
    position = span.end;
  }
  if (position < text.length) parts.push({ text: text.slice(position) });
  return parts;
}

// "pending" until the verdict arrives, then "checked" or "flagged".
function sentenceState(sentence, minScore) {
  const verdict = sentence.verdict;
  if (!verdict) return "pending";
  if (verdict.error) return "unchecked";
  return (verdict.spans || []).some((span) => span.score >= minScore) ? "flagged" : "checked";
}

// The words of a sentence, with the unsupported parts marked.
function SentenceText({ sentence, minScore }) {
  const verdict = sentence.verdict;
  return splitBySpans(sentence.text, verdict && verdict.spans, minScore).map((part, i) =>
    part.score !== undefined ? (
      <mark key={i} tabIndex={0}>
        {part.text}
        <span className="flag-note" role="tooltip">
          Not found in the cited passages. Detector confidence {Math.round(part.score * 100)}%.
        </span>
      </mark>
    ) : (
      <React.Fragment key={i}>{part.text}</React.Fragment>
    )
  );
}

// Portrait of a speaker: the right half of the episode thumbnail, which
// shows the guest's face on a black background. Speakers without a usable
// thumbnail get their initials.
function Portrait({ speaker }) {
  const sizes = ["maxresdefault", "mqdefault"];
  const [step, setStep] = useState(0);
  useEffect(() => setStep(0), [speaker.portrait]);

  const initials = speaker.name
    .replace(/\(.*?\)/g, "")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");

  if (!speaker.portrait || step >= sizes.length) {
    return <div className="portrait portrait-initials" aria-hidden="true">{initials}</div>;
  }
  return (
    <div className="portrait">
      <img
        src={`https://i.ytimg.com/vi/${speaker.portrait}/${sizes[step]}.jpg`}
        alt={`${speaker.name}, from the episode thumbnail`}
        // A missing size comes back as a tiny placeholder image.
        onLoad={(event) => event.target.naturalWidth <= 120 && setStep(step + 1)}
        onError={() => setStep(step + 1)}
      />
    </div>
  );
}

// One speaker's feed on the stage. link is "standby", "connecting" or
// "connected".
function Lectern({ speaker, side, active, speaking, link }) {
  return (
    <div className={`lectern lectern-${side} link-${link} ${active ? "is-active" : ""}`}>
      <div className="feed">
        <Portrait speaker={speaker} />
        <div className="feed-noise" aria-hidden="true" />
        <div className="feed-tag">
          <span className="signal" aria-hidden="true"><i /><i /><i /><i /></span>
          {speaking ? "Speaking" : LINK_LABELS[link]}
        </div>
      </div>
      <div className="lectern-name">{speaker.name}</div>
      <div className="lectern-meta">
        {speaking ? (
          <span className="wave" aria-label="speaking">
            <i /><i /><i /><i /><i />
          </span>
        ) : (
          <span>{speaker.entries ? `${speaker.entries.toLocaleString()} passages` : ""}</span>
        )}
      </div>
    </div>
  );
}

// The large sentence in the middle of the stage. It changes quickly, so it
// only carries the red marking; the verdict stamp of each sentence is in
// the record below, where it stays.
function Caption({ view, minScore, onCite }) {
  if (view.kind === "sentence") {
    const { sentence, turn } = view;
    const state = sentenceState(sentence, minScore);
    const first = turn.evidence.find((e) => e.n === sentence.citations[0]);
    return (
      <div className={`caption caption-${view.side} caption-${state}`}>
        <p className={`caption-text ${sentence.text.length > 190 ? "caption-long" : ""}`}>
          <SentenceText sentence={sentence} minScore={minScore} />
        </p>
        <div className="caption-foot">
          {first && state !== "pending" && (
            <button className="caption-source" onClick={() => onCite(first, turn, sentence)}>
              {sourceLabel(first)}
            </button>
          )}
        </div>
      </div>
    );
  }
  if (view.kind === "dialing") {
    return (
      <div className="caption caption-host">
        <div className="caption-role">Connecting the guests</div>
        <ul className="dial">
          {view.lines.map((line) => (
            <li key={line.name} className={line.ready ? "is-ready" : ""}>
              <span>{line.name}</span>
              <span>{line.passages.toLocaleString()} passages</span>
              <span>{line.ready ? "ready" : "loading"}</span>
            </li>
          ))}
        </ul>
      </div>
    );
  }
  if (view.kind === "waiting") {
    return (
      <div className={`caption caption-${view.side}`}>
        <p className="caption-text caption-quiet">
          Searching what {view.name} said<span className="caret" aria-hidden="true" />
        </p>
      </div>
    );
  }
  if (view.kind === "host") {
    return (
      <div className="caption caption-host">
        <div className="caption-role">Moderator</div>
        <p className="caption-text caption-quiet">{view.text}</p>
      </div>
    );
  }
  if (view.kind === "abstain") {
    return (
      <div className={`caption caption-${view.side}`}>
        <p className="caption-text caption-quiet">{view.text}</p>
      </div>
    );
  }
  return null;
}

// One speaker turn in the record below the stage.
function RecordTurn({ turn, side, minScore, focus, live, onPick, onCite }) {
  const checked = turn.sentences.filter((s) => s.verdict).length;
  const flagged = turn.sentences.filter((s) => sentenceState(s, minScore) === "flagged").length;
  const status =
    checked < turn.sentences.length
      ? { text: `checking ${turn.sentences.length - checked}`, tone: "" }
      : flagged > 0
        ? { text: `${flagged} of ${turn.sentences.length} flagged`, tone: "flag" }
        : { text: `${turn.sentences.length} verified`, tone: "ok" };

  return (
    <article className={`entry entry-${side}`}>
      <header className="entry-head">
        <span className="entry-name">{turn.name}</span>
        <span className="entry-meta">
          {turn.t !== undefined ? `${turn.t.toFixed(1)} s` : ""}
          <span>retrieved {turn.evidence.length}</span>
          <span>best match {Math.max(...turn.evidence.map((e) => e.similarity)).toFixed(2)}</span>
          {turn.sentences.length > 0 && (
            <span className={`entry-status entry-status-${status.tone}`}>{status.text}</span>
          )}
        </span>
      </header>
      <p className="entry-text">
        {turn.sentences.map((sentence) => {
          const state = sentenceState(sentence, minScore);
          const picked = focus && focus.turnId === turn.turnId && focus.sentenceId === sentence.id;
          return (
            <span key={sentence.id} className={`sentence sentence-${state} ${picked ? "is-picked" : ""}`}>
              <span
                className="sentence-words"
                role="button"
                tabIndex={0}
                onClick={() => onPick(turn, sentence)}
                onKeyDown={(event) => event.key === "Enter" && onPick(turn, sentence)}
              >
                <SentenceText sentence={sentence} minScore={minScore} />
              </span>
              {sentence.citations.map((n) => {
                const item = turn.evidence.find((e) => e.n === n);
                return item ? (
                  <button
                    key={n}
                    className="cite"
                    onClick={() => onCite(item, turn, sentence)}
                    aria-label={`Show source ${n}`}
                  >
                    {n}
                  </button>
                ) : null;
              })}
              {state === "checked" && <span className="stamp stamp-ok">Verified</span>}
              {state === "flagged" && <span className="stamp stamp-flag">Unsupported</span>}{" "}
            </span>
          );
        })}
        {/* The cursor shows only while this turn is still being written. */}
        {live && !turn.done && <span className="caret" aria-hidden="true" />}
      </p>
    </article>
  );
}

// The passage text with the part closest to the selected sentence
// highlighted and scrolled into view.
function Passage({ text, sentence }) {
  const boxRef = useRef(null);
  const part = useMemo(
    () => (sentence ? closestPassagePart(text, sentence) : null),
    [text, sentence]
  );

  useEffect(() => {
    const box = boxRef.current;
    const match = box && box.querySelector(".match");
    box.scrollTop = match ? Math.max(0, match.offsetTop - box.offsetTop - 12) : 0;
  }, [part, text]);

  return (
    <>
      <blockquote ref={boxRef}>
        {part ? (
          <>
            {text.slice(0, part.start)}
            <span className="match">{text.slice(part.start, part.end)}</span>
            {text.slice(part.end)}
          </>
        ) : (
          text
        )}
      </blockquote>
      {sentence && (
        <div className="match-note">
          {part
            ? "Highlighted: the part of the passage closest in wording to the selected sentence."
            : "No part of this passage is close in wording to the sentence. The sentence may rephrase it or go beyond it."}
        </div>
      )}
    </>
  );
}

function SourcePanel({ item, turn, sentence, onCite }) {
  if (!item) {
    return (
      <aside className="source">
        <h2>Source</h2>
        <p className="source-empty">
          Select a sentence or a citation number to see where it comes from. The video
          plays from the exact moment the speaker said it.
        </p>
      </aside>
    );
  }
  const isVideo = Boolean(item.video_id) && item.start_sec >= 0;
  return (
    <aside className="source">
      <h2>Source</h2>
      {isVideo ? (
        <div className="player">
          <iframe
            key={`${item.video_id}-${item.start_sec}`}
            src={`https://www.youtube.com/embed/${item.video_id}?start=${Math.floor(
              item.start_sec
            )}&autoplay=1`}
            title={item.title}
            allow="autoplay; encrypted-media; picture-in-picture"
            allowFullScreen
          />
        </div>
      ) : null}
      <div className="source-card">
        <div className="source-title">{item.title}</div>
        <div className="source-meta">
          {isVideo ? `At ${formatTime(item.start_sec)}` : item.date || "Date unknown"}
        </div>
        <Passage text={item.text} sentence={sentence ? sentence.text : ""} />
        <a href={item.url} target="_blank" rel="noreferrer">
          {isVideo
            ? "Open on YouTube at this moment"
            : item.source_type !== "tweet"
              ? "Open the source"
              : item.url.includes("/search?")
                ? "Find this post on X"
                : "Open the original post"}
        </a>
        {item.passage_url && (
          <a href={item.passage_url} target="_blank" rel="noreferrer">
            Open the transcript at this passage
          </a>
        )}
        <div className="source-entry">
          Database entry {item.id}
          {item.source_file ? `, built from data/raw/${item.source_file}` : ""}
        </div>
      </div>
      {turn && (
        <ol className="source-list">
          {turn.evidence.map((e) => (
            <li key={e.id}>
              <button className={e.id === item.id ? "current" : ""} onClick={() => onCite(e, turn, sentence)}>
                <span className="source-number">{e.n}</span>
                <span>{sourceLabel(e)}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}

export default function App() {
  const [config, setConfig] = useState(null);
  const [loadError, setLoadError] = useState("");
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [topic, setTopic] = useState("");
  const [mode, setMode] = useState("strict");
  const [rounds, setRounds] = useState(3); // 3 questions = 6 speaker turns
  const [minScore, setMinScore] = useState(0.5);
  // Key of the detector that checks the next debate (see /api/config).
  const [detectorKey, setDetectorKey] = useState("");
  // The sentence and source the reader picked: { item, turnId, sentenceId }.
  // null means the stage follows the debate live.
  const [focus, setFocus] = useState(null);
  const [suggestions, setSuggestions] = useState([]); // topics both speakers talked about
  const [suggestState, setSuggestState] = useState("idle"); // idle | loading | done
  const topicEdited = useRef(false); // true once the user typed a topic
  // State of each speaker's feed: "standby", "connecting" or "connected".
  const [links, setLinks] = useState({ a: "standby", b: "standby" });
  const linkTimers = useRef([]);
  const [elapsed, setElapsed] = useState(0); // seconds since the debate started
  const [airedTopic, setAiredTopic] = useState(""); // topic of the debate on the stage
  const [showOptions, setShowOptions] = useState(false);
  const { state, start, stop, paused, pause, resume } = useDebate();
  // Time spent paused, so the clock on the stage stops while paused.
  const pausedTotal = useRef(0);
  const pausedSince = useRef(0);
  const recordRef = useRef(null);
  const followRef = useRef(true);

  // Load speakers and preset topics once.
  useEffect(() => {
    fetch("/api/config")
      .then((response) => {
        if (!response.ok) throw new Error(`Server answered ${response.status}`);
        return response.json();
      })
      .then((data) => {
        setConfig(data);
        // Start with the configured pair if both speakers are available.
        const keys = data.speakers.map((s) => s.key);
        const pair = (data.default_pair || []).filter((key) => keys.includes(key));
        if (pair.length === 2) {
          setA(pair[0]);
          setB(pair[1]);
        } else if (keys.length >= 2) {
          setA(keys[0]);
          setB(keys[1]);
        }
        if (data.topics.length > 0) setTopic(data.topics[0]);
        const first = (data.detectors || [])[0];
        if (first) {
          // The slider starts at the detector's own recommended threshold.
          setDetectorKey(first.key);
          setMinScore(first.threshold);
        } else {
          setMinScore(Math.max(0.5, data.detector_threshold));
        }
      })
      .catch((error) => setLoadError(`Could not reach the server. ${error.message}`));
  }, []);

  // When the pair changes, ask the server which topics both speakers
  // talked about, and fill in the best one unless the user typed a topic.
  useEffect(() => {
    if (!a || !b || a === b) {
      setSuggestions([]);
      setSuggestState("idle");
      return undefined;
    }
    let current = true;
    setSuggestState("loading");
    fetch(`/api/topics?${new URLSearchParams({ a, b })}`)
      .then((response) => (response.ok ? response.json() : { topics: [] }))
      .then((data) => {
        if (!current) return;
        setSuggestions(data.topics);
        setSuggestState("done");
        if (data.topics.length > 0 && !topicEdited.current) setTopic(data.topics[0].topic);
      })
      .catch(() => {
        if (current) {
          setSuggestions([]);
          setSuggestState("done");
        }
      });
    return () => {
      current = false;
    };
  }, [a, b]);

  // Keep the newest line of the record in view unless the reader scrolled up.
  useEffect(() => {
    const box = recordRef.current;
    if (box && followRef.current) box.scrollTop = box.scrollHeight;
  }, [state.items]);

  // While a debate runs, count the seconds for the timecode on the stage.
  useEffect(() => {
    if (state.status !== "running") return undefined;
    const begun = Date.now();
    pausedTotal.current = 0;
    pausedSince.current = 0;
    setElapsed(0);
    const timer = setInterval(() => {
      const now = Date.now();
      const still = pausedSince.current ? now - pausedSince.current : 0;
      setElapsed((now - begun - pausedTotal.current - still) / 1000);
    }, 250);
    return () => clearInterval(timer);
  }, [state.status]);

  // Remember when a pause began and add its length when it ends.
  useEffect(() => {
    if (paused) {
      pausedSince.current = Date.now();
    } else if (pausedSince.current) {
      pausedTotal.current += Date.now() - pausedSince.current;
      pausedSince.current = 0;
    }
  }, [paused]);

  useEffect(() => () => linkTimers.current.forEach(clearTimeout), []);

  // Before a debate, choosing other speakers puts the feeds back on standby.
  useEffect(() => {
    if (state.status !== "running") {
      linkTimers.current.forEach(clearTimeout);
      setLinks({ a: "standby", b: "standby" });
    }
  }, [a, b]);

  function onRecordScroll() {
    const box = recordRef.current;
    followRef.current = box.scrollHeight - box.clientHeight - box.scrollTop < 120;
  }

  const running = state.status === "running";
  const detectors = (config && config.detectors) || [];
  const activeDetector = detectors.find((d) => d.key === detectorKey);
  const canStart = config && a && b && a !== b && topic.trim().length >= 3;
  const speakerInfo = (key) =>
    (config && config.speakers.find((s) => s.key === key)) || { key, name: key || "", entries: 0, portrait: "" };

  // During and after a debate the stage shows its two speakers; before the
  // first debate it shows the pair chosen in the control bar.
  const stagePair = state.speakers.length === 2 ? state.speakers.map((s) => s.key) : [a, b];
  const sideOf = (speaker) => (speaker === stagePair[0] ? "a" : "b");

  const onAir = links.a === "connected" && links.b === "connected";
  // The record and the counters stay empty until both feeds are connected.
  const recordItems = state.status === "running" && !onAir ? [] : state.items;
  const turns = recordItems.filter((item) => item.kind === "turn");
  const last = state.items[state.items.length - 1];

  // What the stage shows: the picked sentence, or else the newest thing.
  const view = useMemo(() => {
    if (focus) {
      const turn = turns.find((t) => t.turnId === focus.turnId);
      const sentence = turn && turn.sentences.find((s) => s.id === focus.sentenceId);
      if (sentence) return { kind: "sentence", turn, sentence, side: sideOf(turn.speaker) };
    }
    // The feeds are still being connected: hold the first lines back.
    if (state.status === "running" && !onAir) {
      return {
        kind: "dialing",
        lines: ["a", "b"].map((side, i) => {
          const info = speakerInfo(stagePair[i]);
          return { name: info.name, passages: info.entries, ready: links[side] === "connected" };
        }),
      };
    }
    if (!last) return { kind: "idle" };
    if (last.kind === "host") return { kind: "host", text: last.text };
    if (last.kind === "abstain") return { kind: "abstain", text: last.text, side: sideOf(last.speaker) };
    if (last.sentences.length === 0) {
      return { kind: "waiting", name: last.name, side: sideOf(last.speaker) };
    }
    return {
      kind: "sentence",
      turn: last,
      sentence: last.sentences[last.sentences.length - 1],
      side: sideOf(last.speaker),
    };
  }, [focus, state.items, state.status, minScore, links, config]);

  const activeSide = view.side || "";
  // Nobody is speaking once the debate has ended or was stopped.
  const speakingSide =
    running && !paused && onAir && !focus && last && last.kind === "turn" && !last.done
      ? sideOf(last.speaker)
      : "";
  const stageState =
    state.status === "running"
      ? paused ? "paused" : onAir ? "on-air" : "connecting"
      : state.status === "ended" ? "ended" : "standby";
  const shownSeconds =
    state.status === "ended" && state.timing && state.timing.seconds !== undefined
      ? state.timing.seconds
      : state.status === "running"
        ? elapsed
        : 0;

  const totals = useMemo(() => {
    let sentences = 0;
    let checked = 0;
    let flagged = 0;
    for (const turn of turns) {
      for (const s of turn.sentences) {
        sentences += 1;
        if (s.verdict) checked += 1;
        if (sentenceState(s, minScore) === "flagged") flagged += 1;
      }
    }
    return { sentences, checked, flagged };
  }, [state.items, minScore]);

  const focusTurn = focus ? turns.find((t) => t.turnId === focus.turnId) : null;
  const focusSentence = focusTurn ? focusTurn.sentences.find((s) => s.id === focus.sentenceId) : null;

  // Show a source in the panel and put its sentence on the stage.
  function cite(item, turn, sentence) {
    setFocus({ item, turnId: turn.turnId, sentenceId: sentence ? sentence.id : null });
  }

  // Selecting a sentence in the record shows it on the stage with its
  // first source.
  function pick(turn, sentence) {
    const item = turn.evidence.find((e) => e.n === sentence.citations[0]) || turn.evidence[0];
    setFocus({ item, turnId: turn.turnId, sentenceId: sentence.id });
  }

  function launch(request) {
    setFocus(null);
    followRef.current = true;
    // Connect the two feeds one after the other. The request to the server
    // starts at the same moment, so the sequence fills the time until the
    // first sentence is ready.
    linkTimers.current.forEach(clearTimeout);
    setLinks({ a: "connecting", b: "connecting" });
    linkTimers.current = ["a", "b"].map((side) =>
      setTimeout(() => setLinks((now) => ({ ...now, [side]: "connected" })), CONNECT_AFTER[side])
    );
    setAiredTopic(request.topic);
    start({ ...request, detector: detectorKey });
  }

  // Switch the detector for the next debate and move the slider to its
  // recommended threshold, because the two detectors use different scales.
  function chooseDetector(key) {
    const chosen = detectors.find((d) => d.key === key);
    if (!chosen) return;
    setDetectorKey(key);
    setMinScore(chosen.threshold);
  }

  function begin(event) {
    event.preventDefault();
    if (canStart) launch({ a, b, topic: topic.trim(), mode, rounds });
  }

  // Start the debate that is configured for demonstrations with one click.
  function runDemo() {
    const demo = config.demo;
    topicEdited.current = true; // keep the demo topic when suggestions arrive
    setA(demo.a);
    setB(demo.b);
    setTopic(demo.topic);
    setMode(demo.mode);
    setRounds(demo.rounds);
    launch(demo);
  }

  return (
    <div className="app">
      <form className="controls" onSubmit={begin}>
        <div className="brand">
          <h1>Debate Arena</h1>
          <span className={`status status-${state.status}`}>{STATUS_LABELS[state.status]}</span>
        </div>
        <div className="matchup">
          <select value={a} onChange={(e) => setA(e.target.value)} aria-label="First speaker" disabled={running}>
            {(config ? config.speakers : []).map((s) => (
              <option key={s.key} value={s.key}>{s.name} ({s.entries})</option>
            ))}
          </select>
          <span className="versus">vs</span>
          <select value={b} onChange={(e) => setB(e.target.value)} aria-label="Second speaker" disabled={running}>
            {(config ? config.speakers : []).map((s) => (
              <option key={s.key} value={s.key}>{s.name} ({s.entries})</option>
            ))}
          </select>
        </div>
        <input
          className="topic"
          list="preset-topics"
          value={running ? airedTopic : topic}
          onChange={(e) => {
            topicEdited.current = true;
            setTopic(e.target.value);
          }}
          placeholder="What should they debate?"
          aria-label="Debate topic"
          maxLength={200}
          disabled={running}
        />
        <datalist id="preset-topics">
          {(config ? config.topics : []).map((t) => <option key={t} value={t} />)}
        </datalist>
        <div className="actions">
          {!running && (
            <button
              type="button"
              className={`quiet ${showOptions ? "is-open" : ""}`}
              aria-expanded={showOptions}
              onClick={() => setShowOptions((open) => !open)}
            >
              Options
            </button>
          )}
          {/* The two buttons have different keys so React creates a new
              element instead of turning the Stop button into the submit
              button during the click, which started a new debate. */}
          {/* Pause only holds the display; the server keeps going (useDebate). */}
          {running && (
            <button
              key="pause"
              type="button"
              className="quiet"
              aria-pressed={paused}
              onClick={(event) => {
                event.preventDefault();
                if (paused) resume();
                else pause();
              }}
            >
              {paused ? "Resume" : "Pause"}
            </button>
          )}
          {running ? (
            <button
              key="stop"
              type="button"
              className="primary stop"
              onClick={(event) => {
                event.preventDefault();
                stop();
              }}
            >
              End debate
            </button>
          ) : (
            <button key="start" type="submit" className="primary" disabled={!canStart}>Start debate</button>
          )}
        </div>
        {/* Everything below the main row is only needed before a debate. */}
        {!running && (
        <div className="options">
          {a && b && a !== b && suggestState !== "idle" && (
            <div className="suggestions">
              {suggestState === "loading" ? (
                <span>Looking for topics both of them talked about</span>
              ) : suggestions.length === 0 ? (
                <span>These two did not talk about the same subjects. Try another pair, or type a topic.</span>
              ) : (
                <>
                  <span>Both talked about</span>
                  {suggestions.map((item) => (
                    <button
                      key={`${item.a}|${item.b}`}
                      type="button"
                      className={`chip ${topic === item.topic ? "chip-active" : ""}`}
                      title={`From the chapters "${item.a}" and "${item.b}"`}
                      disabled={running}
                      onClick={() => {
                        topicEdited.current = false;
                        setTopic(item.topic);
                      }}
                    >
                      {item.topic}
                    </button>
                  ))}
                </>
              )}
            </div>
          )}
          {showOptions && (
            <div className="settings">
              <label>
                Wording
                <select value={mode} onChange={(e) => setMode(e.target.value)}>
                  {Object.entries(MODE_LABELS).map(([key, label]) => (
                    <option key={key} value={key}>{label}</option>
                  ))}
                </select>
              </label>
              <label>
                Questions
                <select value={rounds} onChange={(e) => setRounds(Number(e.target.value))}>
                  {[2, 3, 4, 6, 8, 12].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </label>
            </div>
          )}
        </div>
        )}
      </form>

      <div className="layout">
        <main className="main">
          <section className={`stage stage-${stageState} ${activeSide ? `stage-${activeSide}` : ""}`}>
            <header className="stage-bar">
              <span className={`air air-${stageState}`}>
                {{ "on-air": "On air", paused: "Paused", connecting: "Connecting", ended: "Ended", standby: "Standby" }[stageState]}
              </span>
              <span className="stage-topic">{state.status === "idle" ? "" : airedTopic}</span>
              <span className="stage-clock">{timecode(shownSeconds)}</span>
            </header>
            <Lectern
              speaker={speakerInfo(stagePair[0])}
              side="a"
              link={links.a}
              active={activeSide === "a"}
              speaking={speakingSide === "a"}
            />

            <div className="stage-center">
              {loadError && <p className="notice notice-error">{loadError}</p>}
              {a && a === b && <p className="notice notice-error">Choose two different speakers.</p>}
              {view.kind === "idle" ? (
                <div className="intro">
                  <p>
                    Two people who never answered each other, debating in their own words.
                    Every sentence is built from what they said on the podcast, linked to the
                    exact moment in the video, and checked by a hallucination detector.
                  </p>
                  {config && config.demo && (
                    <button type="button" className="primary demo" onClick={runDemo}>
                      Run the demo debate
                    </button>
                  )}
                  {config && (
                    <p className="intro-facts">
                      {config.entries.toLocaleString()} source passages. Text by {config.llm_model},
                      served on this machine.
                      {config.sample_mode ? " Sample mode: speakers and statements are invented." : ""}
                    </p>
                  )}
                </div>
              ) : (
                <Caption view={view} minScore={minScore} onCite={cite} />
              )}
              {focus && running && (
                <button className="live-button" onClick={() => setFocus(null)}>Back to live</button>
              )}
            </div>

            <Lectern
              speaker={speakerInfo(stagePair[1])}
              side="b"
              link={links.b}
              active={activeSide === "b"}
              speaking={speakingSide === "b"}
            />
          </section>

          <dl className="tally">
            <div><dt>Sentences</dt><dd>{totals.sentences}</dd></div>
            <div><dt>Checked</dt><dd>{totals.checked}</dd></div>
            <div><dt>Flagged</dt><dd className={totals.flagged ? "tally-flagged" : ""}>{totals.flagged}</dd></div>
            {/* The slider sits next to the count it changes. It can be moved
                during and after a debate. */}
            <div className="tally-control">
              {detectors.length > 1 && (
                <div className="detector-switch" role="group" aria-label="Detector for the next debate">
                  {detectors.map((d) => (
                    <button
                      key={d.key}
                      type="button"
                      title={d.label}
                      className={d.key === detectorKey ? "is-on" : ""}
                      aria-pressed={d.key === detectorKey}
                      disabled={running}
                      onClick={() => chooseDetector(d.key)}
                    >
                      {d.label.split(":")[0]}
                    </button>
                  ))}
                </div>
              )}
              <dt><label htmlFor="min-score">Flag when at least {Math.round(minScore * 100)}% sure</label></dt>
              <dd>
                <input
                  id="min-score"
                  type="range"
                  min={activeDetector ? activeDetector.lowest : config ? config.detector_threshold : 0.3}
                  max={0.95}
                  step={0.05}
                  value={minScore}
                  onChange={(e) => setMinScore(Number(e.target.value))}
                />
              </dd>
            </div>
            <div>
              <dt>Time</dt>
              <dd>{state.timing && state.timing.seconds !== undefined ? `${state.timing.seconds.toFixed(1)} s` : "-"}</dd>
            </div>
            <div>
              <dt>First sentence</dt>
              <dd>
                {state.timing && state.timing.first_sentence_seconds != null
                  ? `${state.timing.first_sentence_seconds.toFixed(1)} s`
                  : "-"}
              </dd>
            </div>
            <div>
              <dt>Detector, per sentence</dt>
              <dd>
                {state.timing && state.timing.detector_ms_mean != null
                  ? `${Math.round(state.timing.detector_ms_mean)} ms`
                  : "-"}
              </dd>
            </div>
          </dl>

          <section className="record" ref={recordRef} onScroll={onRecordScroll} aria-label="Record of the debate">
            {recordItems.length === 0 && (
              <p className="record-empty">The record of the debate appears here, sentence by sentence.</p>
            )}
            {recordItems.map((item, i) => {
              if (item.kind === "host") {
                return <p key={i} className="host"><span>Moderator</span>{item.text}</p>;
              }
              if (item.kind === "abstain") {
                return <p key={i} className={`abstain abstain-${sideOf(item.speaker)}`}>{item.text}</p>;
              }
              return (
                <RecordTurn
                  key={i}
                  turn={item}
                  side={sideOf(item.speaker)}
                  minScore={minScore}
                  focus={focus}
                  live={running && !paused}
                  onPick={pick}
                  onCite={cite}
                />
              );
            })}
            {state.status === "ended" && (
              <p className="notice">{END_MESSAGES[state.endReason] || "The debate ended."}</p>
            )}
            {state.status === "error" && (
              <p className="notice notice-error">
                {state.error} Check that the server and the language model are running, then start again.
              </p>
            )}
          </section>
        </main>

        <div className="side">
          <SourcePanel
            item={focus ? focus.item : null}
            turn={focusTurn}
            sentence={focusSentence}
            onCite={cite}
          />
          <p className="disclosure">
            Speaker text is written by a language model from the cited passages. It is not a
            quotation. Portraits are the thumbnails of the cited episodes. Moderator lines are
            generated and are not checked.
          </p>
        </div>
      </div>
    </div>
  );
}
