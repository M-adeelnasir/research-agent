'use client';

import { Handle, Position, type NodeProps } from '@xyflow/react';

import type { NodeEvent } from '@/lib/useResearchStream';

export type AgentStatus = 'idle' | 'running' | 'done';

export interface AgentNodeData extends Record<string, unknown> {
  name: string;
  emoji: string;
  label: string;
  status: AgentStatus;
  event: NodeEvent | null;
}

const STATUS_STYLES: Record<AgentStatus, string> = {
  idle: 'bg-gray-50 border-gray-300 text-gray-500',
  running: 'bg-yellow-50 border-yellow-400 text-yellow-900 shadow-md ring-2 ring-yellow-300 ring-opacity-50 animate-pulse',
  done: 'bg-green-50 border-green-400 text-green-900 shadow-sm',
};

const STATUS_ICON: Record<AgentStatus, string> = {
  idle: '⏸',
  running: '⚡',
  done: '✅',
};

const STATUS_BADGE: Record<AgentStatus, string> = {
  idle: 'bg-gray-200 text-gray-600',
  running: 'bg-yellow-400 text-yellow-900',
  done: 'bg-green-500 text-white',
};

function formatSummary(name: string, event: NodeEvent | null): string {
  if (!event) return '';
  switch (name) {
    case 'planner':
      return `${event.sub_questions_count ?? 0} sub-Qs · ${event.complexity ?? '?'}`;
    case 'searcher_dispatcher':
      return `${event.findings_total ?? 0} findings · ${event.round_failures ?? 0} failed`;
    case 'critic':
      return `${event.overall_quality ?? '?'} · ${event.gaps_count ?? 0} gaps · iter ${event.iterations ?? 0}`;
    case 'fact_checker':
      return `${event.confirmed ?? 0}/${event.claims_checked ?? 0} confirmed`;
    case 'synthesizer':
      return `${event.sections_count ?? 0} sections · ${event.overall_confidence ?? 0}/100`;
    case 'browser_worker':
      return `${event.sources_enriched ?? 0}/${event.sources_total ?? 0} pages`;
    case 'citation_verifier':
      return `${event.warnings_count ?? 0} warnings (${event.very_weak_count ?? 0} very weak)`;
    default:
      return '';
  }
}

export default function AgentNode(props: NodeProps) {
  const data = props.data as AgentNodeData;
  const event = data.event;
  const elapsedSec =
    event && typeof event.elapsed_ms === 'number'
      ? (event.elapsed_ms / 1000).toFixed(1)
      : null;

  return (
    <div
      className={`min-w-[230px] px-3 py-2 rounded-lg border-2 transition-all ${STATUS_STYLES[data.status]}`}
    >
      {/* Handles — invisible, just connection points */}
      <Handle id="top" type="target" position={Position.Top} className="!w-1 !h-1 !bg-transparent !border-0" />
      <Handle id="bottom" type="source" position={Position.Bottom} className="!w-1 !h-1 !bg-transparent !border-0" />
      <Handle id="left-target" type="target" position={Position.Left} className="!w-1 !h-1 !bg-transparent !border-0" />
      <Handle id="left-source" type="source" position={Position.Left} className="!w-1 !h-1 !bg-transparent !border-0" />

      {/* Header */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-lg leading-none flex-shrink-0">{data.emoji}</span>
          <span className="font-semibold text-sm truncate">{data.label}</span>
        </div>
        <span
          className={`text-[10px] px-1.5 py-0.5 rounded-full font-bold uppercase tracking-wider ${STATUS_BADGE[data.status]}`}
        >
          {STATUS_ICON[data.status]}
        </span>
      </div>

      {/* Summary (only when done) */}
      {data.status === 'done' && (
        <div className="mt-1.5 text-xs leading-snug">
          {elapsedSec && (
            <div className="font-mono text-[11px] text-gray-600">{elapsedSec}s</div>
          )}
          <div className="text-gray-700">{formatSummary(data.name, event)}</div>
        </div>
      )}

      {/* Running indicator */}
      {data.status === 'running' && (
        <div className="mt-1.5 text-xs text-yellow-800 italic">working…</div>
      )}
    </div>
  );
}
