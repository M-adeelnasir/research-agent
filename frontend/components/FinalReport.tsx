'use client';

import ReactMarkdown from 'react-markdown';

import type { ResearchResponse } from '@/lib/api';

interface Props {
  report: ResearchResponse | null;
  isLoading: boolean;
}

// Tailwind arbitrary variants to style react-markdown's output
// without requiring @tailwindcss/typography.
const PROSE_STYLES =
  'text-gray-700 leading-relaxed [&_p]:mb-3 [&_strong]:font-semibold [&_strong]:text-gray-900 ' +
  '[&_ul]:list-disc [&_ul]:pl-6 [&_ul]:mb-3 [&_ol]:list-decimal [&_ol]:pl-6 [&_ol]:mb-3 ' +
  '[&_li]:mb-1 [&_a]:text-indigo-600 [&_a]:underline hover:[&_a]:text-indigo-700 ' +
  '[&_code]:bg-gray-100 [&_code]:px-1 [&_code]:py-0.5 [&_code]:rounded [&_code]:text-sm';

export default function FinalReport({ report, isLoading }: Props) {
  if (isLoading) {
    return (
      <div className="p-6 bg-gray-50 rounded-lg border border-dashed border-gray-300 text-gray-500 text-sm text-center">
        Fetching full report…
      </div>
    );
  }

  if (!report?.final_report) {
    return (
      <div className="p-6 bg-gray-50 rounded-lg border border-dashed border-gray-300 text-gray-500 text-sm text-center">
        The final report will appear here after the swarm completes.
      </div>
    );
  }

  const r = report.final_report;

  return (
    <article className="space-y-6">
      <header className="border-b border-gray-200 pb-4">
        <h1 className="text-2xl font-bold text-gray-900">{r.title}</h1>
        <div className="mt-3 flex flex-wrap gap-2 text-xs">
          <span className="px-2 py-1 bg-indigo-100 text-indigo-800 rounded font-medium">
            Confidence: {r.overall_confidence}/100
          </span>
          <span className="px-2 py-1 bg-gray-100 text-gray-700 rounded">
            {r.sub_questions_addressed} sub-questions
          </span>
          <span className="px-2 py-1 bg-green-100 text-green-800 rounded">
            {r.claims_confirmed}/{r.claims_verified} claims confirmed
          </span>
          {r.claims_contradicted > 0 && (
            <span className="px-2 py-1 bg-red-100 text-red-800 rounded">
              {r.claims_contradicted} contradicted
            </span>
          )}
        </div>
      </header>

      <section>
        <h2 className="text-lg font-bold text-gray-800 mb-2">Executive Summary</h2>
        <div className={PROSE_STYLES}>
          <ReactMarkdown>{r.executive_summary}</ReactMarkdown>
        </div>
      </section>

      {r.sections.map((section, idx) => (
        <section key={idx}>
          <h2 className="text-lg font-bold text-gray-800 mb-2">{section.heading}</h2>
          <div className={PROSE_STYLES}>
            <ReactMarkdown>{section.content}</ReactMarkdown>
          </div>
        </section>
      ))}

      <section>
        <h2 className="text-lg font-bold text-gray-800 mb-2">Conclusion</h2>
        <div className={PROSE_STYLES}>
          <ReactMarkdown>{r.conclusion}</ReactMarkdown>
        </div>
      </section>

      {r.citation_warnings.length > 0 && (
        <section className="border border-yellow-300 bg-yellow-50 rounded-lg p-4">
          <h2 className="text-base font-bold text-yellow-900 mb-2">
            ⚠️ Citation Warnings ({r.citation_warnings.length})
          </h2>
          <p className="text-xs text-yellow-800 mb-3">
            These citations may not strongly support the surrounding claim. Verify before using.
          </p>
          <ul className="space-y-2">
            {r.citation_warnings.map((w, idx) => (
              <li key={idx} className="text-sm border-l-2 border-yellow-400 pl-3">
                <div className="flex items-center gap-2">
                  <span
                    className={`inline-block px-2 py-0.5 rounded text-xs font-bold ${
                      w.severity === 'very_weak'
                        ? 'bg-red-200 text-red-900'
                        : 'bg-orange-200 text-orange-900'
                    }`}
                  >
                    [{w.citation_number}] {w.severity.replace('_', ' ')}
                  </span>
                  <span className="text-xs text-gray-600 font-mono">
                    sim: {w.similarity_score.toFixed(2)}
                  </span>
                </div>
                <div className="mt-1 text-xs text-gray-600 italic">
                  &quot;{w.surrounding_text.slice(0, 120)}…&quot;
                </div>
                <div className="mt-1 text-xs text-gray-500">→ {w.cited_source_title}</div>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section>
        <h2 className="text-lg font-bold text-gray-800 mb-2">Sources ({r.sources_cited.length})</h2>
        <ol className="space-y-1 text-sm">
          {r.sources_cited.map((source, idx) => (
            <li key={source.source_id} className="flex gap-2">
              <span className="text-gray-500 font-mono shrink-0 w-6 text-right">[{idx + 1}]</span>
              <div className="flex-1 min-w-0">
                <a
                  href={source.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-indigo-600 hover:underline break-words"
                >
                  {source.title || source.url}
                </a>
                <span className="ml-2 text-xs text-gray-500 whitespace-nowrap">
                  authority: {source.domain_authority}
                </span>
              </div>
            </li>
          ))}
        </ol>
      </section>
    </article>
  );
}
