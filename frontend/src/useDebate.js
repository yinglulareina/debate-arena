// CS 6120 Final Project - Debate Arena
// Team: Ying Lu (lu.y7), Yongxuan Li (li.yongx)
//
// React hook that runs one debate. It opens a Server-Sent Events stream to
// the backend and turns the incoming events into a list of items that the
// page renders: moderator lines, speaker turns and "not addressed" notes.

import { useCallback, useEffect, useReducer, useRef } from "react";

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

  const stop = useCallback(() => {
    if (sourceRef.current) {
      sourceRef.current.close();
      sourceRef.current = null;
    }
    dispatch({ type: "stopped" });
  }, []);

  const start = useCallback(({ a, b, topic, mode, rounds, detector }) => {
    if (sourceRef.current) sourceRef.current.close();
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
        dispatch(event);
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
        dispatch({ type: "error", message: "The connection to the server was lost." });
      }
    };
  }, []);

  // Close the stream when the page is left.
  useEffect(() => () => sourceRef.current && sourceRef.current.close(), []);

  return { state, start, stop };
}
