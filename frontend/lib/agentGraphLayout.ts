/**
 * Static layout for the agent swarm graph.
 *
 * - NODE_ORDER  = the canonical pipeline order
 * - NODE_META   = display info (emoji + human label) per node
 * - Positions   = computed vertically (one column, top to bottom)
 * - Edges       = sequential + the Critic loop back to Searcher Dispatcher
 *
 * Status (`idle`|`running`|`done`) is NOT stored here — it's computed in
 * AgentGraph.tsx from the live SSE event stream.
 */

import type { Edge, Node } from '@xyflow/react';

export const NODE_ORDER = [
  'planner',
  'searcher_dispatcher',
  'critic',
  'fact_checker',
  'synthesizer',
  'browser_worker',
  'citation_verifier',
] as const;

export type NodeName = (typeof NODE_ORDER)[number];

export const NODE_META: Record<NodeName, { emoji: string; label: string }> = {
  planner: { emoji: '🗺️', label: 'Planner' },
  searcher_dispatcher: { emoji: '🔍', label: 'Searcher Dispatcher' },
  critic: { emoji: '🔬', label: 'Critic' },
  fact_checker: { emoji: '🕵️', label: 'Fact-Checker' },
  synthesizer: { emoji: '📝', label: 'Synthesizer' },
  browser_worker: { emoji: '🌐', label: 'Browser Worker' },
  citation_verifier: { emoji: '📎', label: 'Citation Verifier' },
};

// Single column at x=X, vertical spacing of Y_STEP between rows.
const X = 280;
const Y_START = 20;
const Y_STEP = 95;

export function buildInitialNodes(): Node[] {
  return NODE_ORDER.map((name, idx) => ({
    id: name,
    type: 'agent',
    position: { x: X, y: Y_START + idx * Y_STEP },
    data: {
      name,
      ...NODE_META[name],
      status: 'idle' as const,
      event: null,
    },
    // No drag/connection by default
    draggable: false,
    connectable: false,
  }));
}

export function buildInitialEdges(): Edge[] {
  const edges: Edge[] = [];

  // Sequential top-to-bottom edges (planner → searcher_dispatcher → critic → ...)
  for (let i = 0; i < NODE_ORDER.length - 1; i++) {
    const source = NODE_ORDER[i];
    const target = NODE_ORDER[i + 1];
    edges.push({
      id: `${source}-${target}`,
      source,
      target,
      sourceHandle: 'bottom',
      targetHandle: 'top',
      style: { stroke: '#94a3b8', strokeWidth: 2 },
    });
  }

  // The Critic loop — goes back to the Searcher Dispatcher via the left side.
  // Dashed + orange so it's visually distinct from the main flow.
  edges.push({
    id: 'critic-loop',
    source: 'critic',
    target: 'searcher_dispatcher',
    sourceHandle: 'left-source',
    targetHandle: 'left-target',
    type: 'smoothstep',
    label: 'if needs_more_research',
    style: { stroke: '#f97316', strokeWidth: 2, strokeDasharray: '6 4' },
    labelStyle: { fill: '#9a3412', fontSize: 11, fontWeight: 600 },
    labelBgStyle: { fill: '#fff7ed', fillOpacity: 0.95 },
    labelBgPadding: [6, 4],
    labelBgBorderRadius: 4,
  });

  return edges;
}
