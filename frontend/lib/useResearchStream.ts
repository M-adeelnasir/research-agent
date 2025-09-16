'use client';

/**
 * Custom React hook that wraps the browser's EventSource API
 * to consume our /research-v3/stream SSE endpoint.
 *
 * Returns reactive state:
 *   - isStreaming  → true while the stream is open
 *   - events       → list of NodeCompleteEvent as they arrive
 *   - isDone       → true after the 'done' event fires
 *   - error        → error message string, or null
 *   - totalElapsedMs → set after 'done'
 * Plus actions:
 *   - start(query) → opens a new stream
 *   - stop()       → forcibly closes the current stream
 */

import { useCallback, useRef, useState } from 'react';

const BACKEND = 'http://localhost:8000';

export interface NodeEvent {
  node: string;
  elapsed_ms: number;
  // Per-node optional fields (one of these will be set depending on which agent fired)
  sub_questions_count?: number;
  complexity?: string;
  hypothesis?: string;
  findings_total?: number;
  round_success?: number;
  round_failures?: number;
  round_elapsed_seconds?: number;
  overall_quality?: string;
  gaps_count?: number;
  follow_ups_count?: number;
  iterations?: number;
  claims_checked?: number;
  confirmed?: number;
  contradicted?: number;
  sections_count?: number;
  overall_confidence?: number;
  title?: string;
  sources_total?: number;
  sources_enriched?: number;
  warnings_count?: number;
  very_weak_count?: number;
}

// Loose type — matches the FinalReport shape from the backend, but kept as
// `unknown` here to avoid duplicating the type definition.
export type FinalReportPayload = Record<string, unknown>;

export interface StreamState {
  isStreaming: boolean;
  events: NodeEvent[];
  error: string | null;
  totalElapsedMs: number | null;
  isDone: boolean;
  finalReport: FinalReportPayload | null;
}

export function useResearchStream() {
  const [state, setState] = useState<StreamState>({
    isStreaming: false,
    events: [],
    error: null,
    totalElapsedMs: null,
    isDone: false,
    finalReport: null,
  });

  // Refs for resources we need to clean up but don't trigger re-renders.
  const esRef = useRef<EventSource | null>(null);
  const isDoneRef = useRef(false);

  const closeStream = useCallback(() => {
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
  }, []);

  const start = useCallback(
    (query: string) => {
      // If a previous stream is still open, close it first.
      closeStream();
      isDoneRef.current = false;

      setState({
        isStreaming: true,
        events: [],
        error: null,
        totalElapsedMs: null,
        isDone: false,
        finalReport: null,
      });

      const url = `${BACKEND}/research-v3/stream?query=${encodeURIComponent(query)}`;
      const es = new EventSource(url);
      esRef.current = es;

      // Named event: 'start' — we don't need to store, but log it.
      es.addEventListener('start', () => {
        // no-op
      });

      // Named event: 'node_complete' — append to events list.
      es.addEventListener('node_complete', (e) => {
        const messageEvent = e as MessageEvent;
        try {
          const data: NodeEvent = JSON.parse(messageEvent.data);
          setState((prev) => ({ ...prev, events: [...prev.events, data] }));
        } catch (err) {
          console.error('[stream] failed to parse node_complete event:', err);
        }
      });

      // Named event: 'final_report' — the full FinalReport payload, emitted
      // before 'done'. This is what the right-hand panel renders.
      es.addEventListener('final_report', (e) => {
        const messageEvent = e as MessageEvent;
        try {
          const data: FinalReportPayload = JSON.parse(messageEvent.data);
          setState((prev) => ({ ...prev, finalReport: data }));
        } catch (err) {
          console.error('[stream] failed to parse final_report event:', err);
        }
      });

      // Named event: 'done' — finalize state, mark stream complete.
      es.addEventListener('done', (e) => {
        const messageEvent = e as MessageEvent;
        let totalMs: number | null = null;
        try {
          const data = JSON.parse(messageEvent.data);
          totalMs = data.total_elapsed_ms ?? null;
        } catch {
          /* swallow */
        }
        isDoneRef.current = true;
        setState((prev) => ({
          ...prev,
          isStreaming: false,
          isDone: true,
          totalElapsedMs: totalMs,
        }));
        closeStream();
      });

      // Server-emitted error event (custom 'error' SSE event with JSON data).
      es.addEventListener('error', (e) => {
        // EventSource fires its OWN error event on normal disconnect after 'done'.
        // We distinguish: if isDone already fired, this is a normal close — ignore.
        if (isDoneRef.current) {
          return;
        }
        let errorMsg = 'Stream connection failed';
        if (e instanceof MessageEvent && e.data) {
          try {
            const data = JSON.parse(e.data);
            errorMsg = data.error || errorMsg;
          } catch {
            /* swallow */
          }
        }
        setState((prev) => ({ ...prev, isStreaming: false, error: errorMsg }));
        closeStream();
      });
    },
    [closeStream],
  );

  const stop = useCallback(() => {
    closeStream();
    setState((prev) => ({ ...prev, isStreaming: false }));
  }, [closeStream]);

  return { ...state, start, stop };
}
