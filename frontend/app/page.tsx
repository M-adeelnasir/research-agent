'use client';

import AgentGraph from '@/components/AgentGraph';
import EventTimeline from '@/components/EventTimeline';
import FinalReport from '@/components/FinalReport';
import ResearchInput from '@/components/ResearchInput';
import type { ResearchResponse } from '@/lib/api';
import { useResearchStream } from '@/lib/useResearchStream';

export default function Home() {
  const stream = useResearchStream();

  const handleSubmit = (query: string) => {
    stream.start(query);
  };

  // FinalReport renders from whatever was streamed in via the `final_report` SSE event.
  // No second backend call needed.
  const reportForView: ResearchResponse | null = stream.finalReport
    ? ({ final_report: stream.finalReport } as unknown as ResearchResponse)
    : null;

  return (
    <main className="min-h-screen w-full bg-gray-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <header className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900">
            🤖 Agent Swarm — Deep Research
          </h1>
          <p className="mt-2 text-sm text-gray-600 max-w-2xl">
            Multi-agent research system. Planner → parallel Searchers → adversarial
            Critic loop → parallel Fact-Checkers → Synthesizer → Browser Worker →
            embedding-based Citation Verifier. All visible live below.
          </p>
        </header>

        <section className="mb-6">
          <ResearchInput onSubmit={handleSubmit} isStreaming={stream.isStreaming} />
        </section>

        {stream.error && (
          <div className="mb-6 p-4 bg-red-50 border border-red-300 rounded-lg text-sm text-red-800">
            <strong>Error:</strong> {stream.error}
          </div>
        )}

        {/* HERO — live agent graph */}
        <section className="mb-8">
          <div className="flex items-baseline justify-between mb-3">
            <h2 className="text-lg font-bold text-gray-800">Agent Swarm — Live</h2>
            {stream.totalElapsedMs !== null && (
              <span className="text-sm text-green-700 font-semibold">
                ✓ Completed in {(stream.totalElapsedMs / 1000).toFixed(1)}s
              </span>
            )}
          </div>
          <AgentGraph events={stream.events} isStreaming={stream.isStreaming} />
        </section>

        {/* DETAIL — timeline (left) + final report (right) */}
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
          <aside className="lg:col-span-2">
            <EventTimeline
              events={stream.events}
              isStreaming={stream.isStreaming}
              totalElapsedMs={stream.totalElapsedMs}
            />
          </aside>

          <section className="lg:col-span-3 bg-white rounded-lg p-6 shadow-sm border border-gray-200 min-h-[400px]">
            <FinalReport report={reportForView} isLoading={false} />
          </section>
        </div>

        <footer className="mt-12 pt-6 border-t border-gray-200 text-xs text-gray-500 text-center">
          Backend: <code className="bg-gray-100 px-1 py-0.5 rounded">localhost:8000</code> ·
          Langfuse: <code className="bg-gray-100 px-1 py-0.5 rounded">localhost:3000</code>
        </footer>
      </div>
    </main>
  );
}
