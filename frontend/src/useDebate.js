// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// React hook that runs one debate. It opens a Server-Sent Events stream to
// the backend and turns the incoming events into a list of items that the
// page renders: moderator lines, speaker turns and "not addressed" notes.
//
// Pause only holds the display. The server keeps generating; events that
// arrive while paused wait in a buffer and are replayed on resume with
// their original spacing, so the debate continues where the viewer left it.

import { useCallback, useEffect, useReducer, useRef, useState } from "react";

// Longest wait between two replayed events after a resume, in milliseconds.
const MAX_REPLAY_GAP = 1500;

const EMPTY = { status: "idle", items: [], speakers: [], error: "", endReason: "", timing: null };

// Apply one backend event to the state.
function reducer(state, event) {
  switch (event.type) {
    case "reset":
      return { ...EMPTY, status: "running" };
    case "debate_start":
      return { ...state, speakers: event.speakers };
    case "host":
      return { ...state, items: [...state.items, { kind: "host", text: event.text }] };
    case "turn_start":
      return {
        ...state,
        items: [
          ...state.items,
          {
            kind: "turn",
            turnId: event.turn_id,
            speaker: event.speaker,
            name: event.name,
            evidence: event.evidence,
            t: event.t, // seconds since the debate started
            sentences: [],
            done: false,
          },
        ],
      };
    case "sentence":
      return updateTurn(state, event.turn_id, (turn) => ({
        ...turn,
        sentences: [
          ...turn.sentences,
          { id: event.sentence_id, text: event.text, citations: event.citations, verdict: null },
        ],
      }));
    case "citations":
      // Sentences that were shown without a source get the source of the
      // sentence that followed them.
      return updateTurn(state, event.turn_id, (turn) => ({
        ...turn,
        sentences: turn.sentences.map((s) =>
          event.sentence_ids.includes(s.id) ? { ...s, citations: event.citations } : s
        ),
      }));
    case "verdict":
      // The detector result arrives after the sentence is already on screen.
      return updateTurn(state, event.turn_id, (turn) => ({
        ...turn,
        sentences: turn.sentences.map((s) =>
          s.id === event.sentence_id ? { ...s, verdict: event } : s
        ),
      }));
    case "turn_end":
      return updateTurn(state, event.turn_id, (turn) => ({ ...turn, done: true }));
    case "abstain": {
      // If a turn was opened and then abandoned, remove its empty box.
      const items = state.items.filter(
        (item) => !(item.kind === "turn" && item.turnId === event.turn_id)
      );
      return {
        ...state,
        items: [...items, { kind: "abstain", speaker: event.speaker, text: event.text }],
      };
    }
    case "debate_end":
      // The end event carries the timing numbers measured by the server.
      return { ...state, status: "ended", endReason: event.reason, timing: event };
    case "error":
      return { ...state, status: "error", error: event.message };
    case "stopped":
      return state.status === "running" ? { ...state, status: "ended", endReason: "stopped" } : state;
    default:
      return state;
  }
}

function updateTurn(state, turnId, change) {
  return {
    ...state,
    items: state.items.map((item) =>
      item.kind === "turn" && item.turnId === turnId ? change(item) : item
    ),
  };
}

const EVENT_TYPES = [
  "debate_start", "host", "turn_start", "sentence", "citations", "verdict",
  "turn_end", "abstain", "debate_end", "error",
];

export function useDebate() {
  const [state, dispatch] = useReducer(reducer, EMPTY);
  const sourceRef = useRef(null);
  const [paused, setPaused] = useState(false);
  const pausedRef = useRef(false);
  const bufferRef = useRef([]); // [{ event, at }] waiting to be shown
  const timerRef = useRef(null);

  const clearBuffer = useCallback(() => {
    clearTimeout(timerRef.current);
    timerRef.current = null;
    bufferRef.current = [];
  }, []);

  // Show the next buffered event, then wait as long as the original gap
  // to the one after it.
  const replayNext = useCallback(() => {
    timerRef.current = null;
    if (pausedRef.current) return;
    const next = bufferRef.current.shift();
    if (!next) return;
    dispatch(next.event);
    const after = bufferRef.current[0];
    if (after) {
      const gap = Math.min(Math.max(after.at - next.at, 0), MAX_REPLAY_GAP);
      timerRef.current = setTimeout(replayNext, gap);
    }
  }, []);

  // Every incoming event goes through here. While paused, or while older
  // events are still being replayed, it waits its turn in the buffer.
  const deliver = useCallback((event) => {
    if (pausedRef.current || bufferRef.current.length > 0) {
      bufferRef.current.push({ event, at: performance.now() });
      if (!pausedRef.current && !timerRef.current) replayNext();
      return;
    }
    dispatch(event);
  }, [replayNext]);

  const pause = useCallback(() => {
    pausedRef.current = true;
    setPaused(true);
    clearTimeout(timerRef.current);
    timerRef.current = null;
  }, []);

  const resume = useCallback(() => {
    pausedRef.current = false;
    setPaused(false);
    if (!timerRef.current) replayNext();
  }, [replayNext]);

  const stop = useCallback(() => {
    if (sourceRef.current) {
      sourceRef.current.close();
      sourceRef.current = null;
    }
    clearBuffer();
    pausedRef.current = false;
    setPaused(false);
    dispatch({ type: "stopped" });
  }, [clearBuffer]);

  const start = useCallback(({ a, b, topic, mode, rounds, detector }) => {
    if (sourceRef.current) sourceRef.current.close();
    clearBuffer();
    pausedRef.current = false;
    setPaused(false);
    dispatch({ type: "reset" });
    const query = new URLSearchParams({ a, b, topic, mode, rounds: String(rounds) });
    // Which detector checks the sentences; empty means the server default.
    if (detector) query.set("detector", detector);
    const source = new EventSource(`/api/debate?${query}`);
    sourceRef.current = source;

    for (const type of EVENT_TYPES) {
      source.addEventListener(type, (message) => {
        // A dropped connection also fires "error", but without data.
        if (!message.data) return;
        const event = JSON.parse(message.data);
        deliver(event);
        if (type === "debate_end" || type === "error") {
          source.close();
          sourceRef.current = null;
        }
      });
    }
    source.onerror = () => {
      // The browser would reconnect and start a new debate; we do not want that.
      if (sourceRef.current === source) {
        source.close();
        sourceRef.current = null;
        deliver({ type: "error", message: "The connection to the server was lost." });
      }
    };
  }, [clearBuffer, deliver]);

  // Close the stream when the page is left.
  useEffect(() => () => {
    if (sourceRef.current) sourceRef.current.close();
    clearTimeout(timerRef.current);
  }, []);

  return { state, start, stop, paused, pause, resume };
}
