/**
 * REST API client for the FastAPI backend.
 * Streaming is handled separately in useResearchStream.ts (via EventSource).
 */

const BACKEND = 'http://localhost:8000';

export async function fetchFullResearch(query: string): Promise<ResearchResponse> {
  const response = await fetch(
    `${BACKEND}/research-v3?query=${encodeURIComponent(query)}`,
    {
      method: 'GET',
      headers: { Accept: 'application/json' },
    },
  );
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Backend returned ${response.status}: ${text}`);
  }
  return response.json();
}

// ─── Types matching the backend JSON shape ────────────────────────────────────
export interface Section {
  heading: string;
  content: string;
}

export interface CitationWarning {
  citation_number: number;
  section_heading: string;
  surrounding_text: string;
  cited_source_url: string;
  cited_source_title: string;
  similarity_score: number;
  severity: 'weak' | 'very_weak';
}

export interface Source {
  source_id: string;
  url: string;
  title: string;
  snippet: string;
  domain_authority: number;
  tool_name?: string;
}

export interface FinalReport {
  title: string;
  executive_summary: string;
  sections: Section[];
  conclusion: string;
  sources_cited: Source[];
  overall_confidence: number;
  sub_questions_addressed: number;
  claims_verified: number;
  claims_confirmed: number;
  claims_contradicted: number;
  citation_warnings: CitationWarning[];
}

export interface ResearchResponse {
  final_report?: FinalReport;
  // The full state has many more fields, but final_report is what we render.
  [key: string]: unknown;
}
