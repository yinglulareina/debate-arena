// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// The whole page: a control bar, the debate transcript in two lanes (one
// per speaker), and a source panel that shows the video or post behind a
// citation. A sentence is shown in grey as soon as it is generated and
// turns black once the hallucination detector has checked it. Parts that
// the detector could not find in the sources are highlighted.

import React, { useEffect, useMemo, useRef, useState } from "react";
import { useDebate } from "./useDebate.js";

const MODE_LABELS = {
  strict: "Close to the original wording",
  rewrite: "Free rewrite",
};

const END_MESSAGES = {
  max_rounds: "The debate reached the number of questions you chose.",
  no_more_material: "The debate ended: the sources have nothing more on this topic.",
  no_more_questions: "The debate ended: no further question has material from both speakers.",
  stopped: "You stopped the debate.",
};

function formatTime(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rest = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${rest}` : `${m}:${rest}`;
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

function Sentence({ sentence, evidence, minScore, onCite, activeId }) {
  const verdict = sentence.verdict;
  const parts = splitBySpans(sentence.text, verdict && verdict.spans, minScore);
  const flagged = parts.some((part) => part.score !== undefined);
  const state = !verdict ? "pending" : verdict.error ? "unchecked" : flagged ? "flagged" : "checked";

  return (
    <span className={`sentence sentence-${state}`}>
      {parts.map((part, i) =>
        part.score !== undefined ? (
          <mark key={i} title={`Not found in the sources (score ${part.score.toFixed(2)})`}>
            {part.text}
          </mark>
        ) : (
          <React.Fragment key={i}>{part.text}</React.Fragment>
        )
      )}
      {sentence.citations.map((n) => {
        const item = evidence.find((e) => e.n === n);
        if (!item) return null;
        return (
          <button
            key={n}
            className={`cite ${activeId === item.id ? "cite-active" : ""}`}
            onClick={() => onCite(item)}
            aria-label={`Show source ${n}`}
          >
            {n}
          </button>
        );
      })}{" "}
    </span>
  );
}

function Turn({ turn, side, minScore, onCite, activeId }) {
  const checked = turn.sentences.filter((s) => s.verdict).length;
  const flagged = turn.sentences.filter(
    (s) => s.verdict && (s.verdict.spans || []).some((span) => span.score >= minScore)
  ).length;

  return (
    <article className={`turn turn-${side}`}>
      <header className="turn-name">{turn.name}</header>
      <p className="turn-text">
        {turn.sentences.map((sentence) => (
          <Sentence
            key={sentence.id}
            sentence={sentence}
            evidence={turn.evidence}
            minScore={minScore}
            onCite={onCite}
            activeId={activeId}
          />
        ))}
        {!turn.done && <span className="caret" aria-hidden="true" />}
      </p>
      {turn.sentences.length > 0 && (
        <footer className="turn-status">
          {checked < turn.sentences.length
            ? `Checking ${turn.sentences.length - checked} of ${turn.sentences.length} sentences`
            : flagged > 0
              ? `${flagged} of ${turn.sentences.length} sentences contain text not found in the sources`
              : turn.sentences.length === 1
                ? "The sentence matches the sources"
                : `All ${turn.sentences.length} sentences match the sources`}
        </footer>
      )}
    </article>
  );
}

function SourcePanel({ item, turn, onCite }) {
  if (!item) {
    return (
      <aside className="source">
        <h2>Sources</h2>
        <p className="source-empty">
          Select a number after a sentence to see where it comes from. The video
          plays from the exact moment the speaker said it.
        </p>
      </aside>
    );
  }
  const isVideo = Boolean(item.video_id) && item.start_sec >= 0;
  return (
    <aside className="source">
      <h2>Sources</h2>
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
        <blockquote>{item.text}</blockquote>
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
              <button className={e.id === item.id ? "current" : ""} onClick={() => onCite(e, turn)}>
                <span className="source-number">{e.n}</span>
                <span>
                  {e.source_type === "tweet" ? "Post" : e.title}
                  {e.start_sec >= 0 ? `, ${formatTime(e.start_sec)}` : e.date ? `, ${e.date}` : ""}
                </span>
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
  const [selected, setSelected] = useState(null); // { item, turnId }
  const [suggestions, setSuggestions] = useState([]); // topics both speakers talked about
  const [suggestState, setSuggestState] = useState("idle"); // idle | loading | done
  const topicEdited = useRef(false); // true once the user typed a topic
  const { state, start, stop } = useDebate();
  const endRef = useRef(null);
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
        setMinScore(Math.max(0.5, data.detector_threshold));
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

  // Keep the newest sentence in view unless the reader scrolled up.
  useEffect(() => {
    if (followRef.current && endRef.current) {
      endRef.current.scrollIntoView({ block: "end" });
    }
  }, [state.items]);

  useEffect(() => {
    const onScroll = () => {
      const distance =
        document.documentElement.scrollHeight - window.innerHeight - window.scrollY;
      followRef.current = distance < 160;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const running = state.status === "running";
  const canStart = config && a && b && a !== b && topic.trim().length >= 3;
  const sideOf = (speaker) => (state.speakers[0] && state.speakers[0].key === speaker ? "a" : "b");

  const totals = useMemo(() => {
    let sentences = 0;
    let checked = 0;
    let flagged = 0;
    for (const item of state.items) {
      if (item.kind !== "turn") continue;
      for (const s of item.sentences) {
        sentences += 1;
        if (s.verdict) checked += 1;
        if (s.verdict && (s.verdict.spans || []).some((span) => span.score >= minScore)) flagged += 1;
      }
    }
    return { sentences, checked, flagged };
  }, [state.items, minScore]);

  const selectedTurn =
    selected && state.items.find((item) => item.kind === "turn" && item.turnId === selected.turnId);

  function begin(event) {
    event.preventDefault();
    if (!canStart) return;
    setSelected(null);
    followRef.current = true;
    start({ a, b, topic: topic.trim(), mode, rounds });
  }

  return (
    <div className="page">
      <form className="controls" onSubmit={begin}>
        <h1>Debate Arena</h1>
        <div className="matchup">
          <select value={a} onChange={(e) => setA(e.target.value)} aria-label="First speaker" disabled={running}>
            {(config ? config.speakers : []).map((s) => (
              <option key={s.key} value={s.key}>{s.name} ({s.entries})</option>
            ))}
          </select>
          <span className="versus">and</span>
          <select value={b} onChange={(e) => setB(e.target.value)} aria-label="Second speaker" disabled={running}>
            {(config ? config.speakers : []).map((s) => (
              <option key={s.key} value={s.key}>{s.name} ({s.entries})</option>
            ))}
          </select>
        </div>
        <input
          className="topic"
          list="preset-topics"
          value={topic}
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
        {running ? (
          <button type="button" className="primary stop" onClick={stop}>Stop debate</button>
        ) : (
          <button type="submit" className="primary" disabled={!canStart}>Start debate</button>
        )}
        {a && b && a !== b && suggestState !== "idle" && (
          <div className="suggestions">
            {suggestState === "loading" ? (
              <span>Looking for topics both of them talked about</span>
            ) : suggestions.length === 0 ? (
              <span>
                These two did not talk about the same subjects. Try another pair, or
                type your own topic.
              </span>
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
        <div className="options">
          <label>
            Wording
            <select value={mode} onChange={(e) => setMode(e.target.value)} disabled={running}>
              {Object.entries(MODE_LABELS).map(([key, label]) => (
                <option key={key} value={key}>{label}</option>
              ))}
            </select>
          </label>
          <label>
            Questions
            <select value={rounds} onChange={(e) => setRounds(Number(e.target.value))} disabled={running}>
              {[2, 3, 4, 6, 8, 12].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </label>
          <label className="sensitivity">
            Flag only when the detector is at least {Math.round(minScore * 100)}% sure
            <input
              type="range"
              min={config ? config.detector_threshold : 0.3}
              max={0.95}
              step={0.05}
              value={minScore}
              onChange={(e) => setMinScore(Number(e.target.value))}
            />
          </label>
        </div>
      </form>

      {loadError && <p className="notice notice-error">{loadError}</p>}
      {a && a === b && <p className="notice notice-error">Choose two different speakers.</p>}

      <div className="layout">
        <main className="stage">
          {state.items.length === 0 && !running && (
            <div className="intro">
              <p>
                Two people who never answered each other, debating in their own words.
                Every sentence is built from what the speaker actually said on the
                podcast, links back to the exact moment in the video, and is checked by
                a detector we trained to find text the sources do not support.
              </p>
              {config && (
                <p className="intro-facts">
                  {config.entries.toLocaleString()} source passages in the database.
                  Text is generated by {config.llm_model}, served on this machine.
                  {config.sample_mode ? " Sample mode: the speakers and statements are invented." : ""}
                </p>
              )}
            </div>
          )}

          {state.items.map((item, i) => {
            if (item.kind === "host") {
              return <p key={i} className="host"><span>Moderator</span>{item.text}</p>;
            }
            if (item.kind === "abstain") {
              return <p key={i} className={`abstain abstain-${sideOf(item.speaker)}`}>{item.text}</p>;
            }
            return (
              <Turn
                key={i}
                turn={item}
                side={sideOf(item.speaker)}
                minScore={minScore}
                activeId={selected ? selected.item.id : ""}
                onCite={(evidence) => setSelected({ item: evidence, turnId: item.turnId })}
              />
            );
          })}

          {state.status === "ended" && (
            <p className="notice">
              {END_MESSAGES[state.endReason] || "The debate ended."}
              {state.timing && state.timing.seconds !== undefined && (
                <span className="timing">
                  {state.timing.turns} turns and {state.timing.sentences} sentences in{" "}
                  {state.timing.seconds.toFixed(1)} s
                  {state.timing.first_sentence_seconds != null
                    ? `, first sentence after ${state.timing.first_sentence_seconds.toFixed(1)} s`
                    : ""}
                  {state.timing.detector_ms_mean != null
                    ? `. Detector: ${Math.round(state.timing.detector_ms_mean)} ms per sentence on average, ${Math.round(state.timing.detector_ms_max)} ms at most.`
                    : "."}
                </span>
              )}
            </p>
          )}
          {state.status === "error" && (
            <p className="notice notice-error">
              {state.error} Check that the server and the language model are running, then start again.
            </p>
          )}
          <div ref={endRef} className="stage-end" />
        </main>

        <div className="side">
          <SourcePanel
            item={selected ? selected.item : null}
            turn={selectedTurn}
            onCite={(evidence, turn) => setSelected({ item: evidence, turnId: turn.turnId })}
          />
          {totals.sentences > 0 && (
            <dl className="tally">
              <div><dt>Sentences</dt><dd>{totals.sentences}</dd></div>
              <div><dt>Checked</dt><dd>{totals.checked}</dd></div>
              <div><dt>Flagged</dt><dd className={totals.flagged ? "tally-flagged" : ""}>{totals.flagged}</dd></div>
            </dl>
          )}
          <p className="disclosure">
            Speaker text is written by a language model from the cited passages. It is not
            a quotation. Moderator lines are generated and are not checked.
          </p>
        </div>
      </div>
    </div>
  );
}
