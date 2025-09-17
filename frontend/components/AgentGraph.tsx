'use client';

import { ReactFlow, Background, Controls, type Node } from '@xyflow/react';
import '@xyflow/react/dist/style.css';

import { useMemo } from 'react';

import AgentNode, { type AgentStatus } from './AgentNode';
import {
  NODE_ORDER,
  buildInitialEdges,
  buildInitialNodes,
} from '@/lib/agentGraphLayout';
import type { NodeEvent } from '@/lib/useResearchStream';

// Register our custom node type.
const nodeTypes = { agent: AgentNode };

interface Props {
  events: NodeEvent[];
  isStreaming: boolean;
}

/**
 * Computes per-node status from the live event stream.
 *
 * Rules:
 *   - Has an event for it           → done
 *   - First-uncompleted + streaming → running
 *   - Anything else                 → idle
 */
function deriveNodes(events: NodeEvent[], isStreaming: boolean): Node[] {
  const eventsByNode = new Map<string, NodeEvent>();
  for (const e of events) {
    eventsByNode.set(e.node, e);
  }

  const initial = buildInitialNodes();
  let foundRunning = false;

  return initial.map((node) => {
    const event = eventsByNode.get(node.id) ?? null;

    let status: AgentStatus;
    if (event) {
      status = 'done';
    } else if (!foundRunning && isStreaming) {
      status = 'running';
      foundRunning = true;
    } else {
      status = 'idle';
    }

    return {
      ...node,
      data: {
        ...node.data,
        status,
        event,
      },
    };
  });
}

export default function AgentGraph({ events, isStreaming }: Props) {
  // Re-derive nodes whenever events or streaming state changes.
  const nodes = useMemo(
    () => deriveNodes(events, isStreaming),
    [events, isStreaming],
  );
  const edges = useMemo(() => buildInitialEdges(), []);

  return (
    <div className="w-full h-[700px] border border-gray-200 rounded-lg bg-white shadow-sm overflow-hidden">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.15 }}
        nodesDraggable={false}
        nodesConnectable={false}
        elementsSelectable={false}
        proOptions={{ hideAttribution: true }}
        minZoom={0.4}
        maxZoom={1.5}
      >
        <Background gap={24} size={1} color="#e5e7eb" />
        <Controls showInteractive={false} className="!shadow-md" />
      </ReactFlow>
    </div>
  );
}

// Re-export for callers that want to know the canonical ordering.
export { NODE_ORDER };
