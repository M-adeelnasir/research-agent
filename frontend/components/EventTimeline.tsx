'use client';

import { NodeEvent } from '@/lib/useResearchStream';

const NODE_META: Record<string, { emoji: string; label: string }> = {
  planner: { emoji: '🗺️', label: 'Planner' },
  searcher_dispatcher: { emoji: '🔍', label: 'Searcher Dispatcher' },
  critic: { emoji: '🔬', label: 'Critic' },
  fact_checker: { emoji: '🕵️', label: 'Fact-Checker' },
  synthesizer: { emoji: '📝', label: 'Synthesizer' },
  browser_worker: { emoji: '🌐', label: 'Browser Worker' },
  citation_verifier: { emoji: '📎', label: 'Citation Verifier' },
};

function getNodeMeta(name: string) {
  return NODE_META[name] ?? { emoji: '⚙️', label: name };
}

function summarize(event: NodeEvent): string {
  switch (event.node) {
    case 'planner':
      return `${event.sub_questions_count ?? '?'} sub-questions · complexity: ${event.complexity ?? '?'}`;
    case 'searcher_dispatcher':
      return `${event.findings_total ?? 0} findings (round: ${event.round_success ?? 0} ok / ${event.round_failures ?? 0} failed in ${event.round_elapsed_seconds ?? 0}s)`;
    case 'critic':
      return `verdict: ${event.overall_quality ?? '?'} · ${event.gaps_count ?? 0} gaps · ${event.follow_ups_count ?? 0} follow-ups · iter ${event.iterations ?? 0}`;
    case 'fact_checker':
      return `${event.claims_checked ?? 0} claims checked · ${event.confirmed ?? 0} confirmed / ${event.contradicted ?? 0} contradicted`;
    case 'synthesizer':
      return `${event.sections_count ?? 0} sections · confidence ${event.overall_confidence ?? '?'}/100`;
    case 'browser_worker':
      return `${event.sources_enriched ?? 0}/${event.sources_total ?? 0} sources enriched (full content fetched)`;
    case 'citation_verifier':
      return `${event.warnings_count ?? 0} citation warnings (${event.very_weak_count ?? 0} very weak)`;
    default:
      return '';
  }
}

interface Props {
  events: NodeEvent[];
  isStreaming: boolean;
  totalElapsedMs: number | null;
}

export default function EventTimeline({ events, isStreaming, totalElapsedMs }: Props) {
  return (
    <div className="space-y-3">
      <h2 className="text-lg font-bold text-gray-800">Agent Activity</h2>

      {events.length === 0 && !isStreaming && (
        <div className="p-4 bg-gray-50 border border-dashed border-gray-300 rounded-lg text-gray-500 text-sm">
          Submit a query to begin. Each agent will appear here as it finishes.
        </div>
      )}

      {events.map((event, idx) => {
        const meta = getNodeMeta(event.node);
        const elapsedSec = (event.elapsed_ms / 1000).toFixed(1);
        return (
          <div
            key={`${event.node}-${idx}`}
            className="flex items-start gap-3 p-3 bg-white border border-gray-200 rounded-lg shadow-sm"
          >
            <span className="text-2xl leading-none flex-shrink-0">{meta.emoji}</span>
            <div className="flex-1 min-w-0">
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-semibold text-gray-900">{meta.label}</span>
                <span className="text-xs text-gray-500 font-mono whitespace-nowrap">{elapsedSec}s</span>
              </div>
              <p className="text-sm text-gray-600 mt-1 break-words">{summarize(event)}</p>
              {event.node === 'planner' && event.hypothesis && (
                <p className="text-xs text-gray-500 mt-1 italic">Hypothesis: {event.hypothesis}</p>
              )}
              {event.node === 'synthesizer' && event.title && (
                <p className="text-xs text-gray-500 mt-1 italic">Title: {event.title}</p>
              )}
            </div>
          </div>
        );
      })}

      {isStreaming && (
        <div className="flex items-center gap-2 p-3 text-sm text-indigo-700 bg-indigo-50 border border-indigo-200 rounded-lg">
          <span className="inline-block w-2 h-2 bg-indigo-600 rounded-full animate-pulse" />
          Agents working…
        </div>
      )}

      {totalElapsedMs !== null && (
        <div className="p-3 bg-green-50 border border-green-300 rounded-lg text-sm text-green-800 font-medium">
          ✓ Completed in {(totalElapsedMs / 1000).toFixed(1)}s
        </div>
      )}
    </div>
  );
}
