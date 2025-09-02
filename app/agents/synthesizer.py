"""
Synthesizer agent — Phase 3 Batch M.

The final author. Takes findings + fact-check results + a unified source list,
and produces a structured FinalReport with inline [N] citations.

Critical design rule — trust-aware language:
- The Synthesizer is told the fact-check verdict for each top claim.
- Confirmed claims get direct language ("X is the case [3]").
- Partial / contradicted / unverifiable claims get hedged language.
This is what makes the system honest about uncertainty instead of confidently wrong.

Cost note: this is the LONGEST LLM call in the system (large context: all findings
+ all fact-checks + all sources). May trigger the Groq → OpenAI fallback on free tier.
"""

import asyncio
import logging

from pydantic import BaseModel, Field

from app.llm.client import call_llm
from app.schemas.fact_checker import FactCheckResult
from app.schemas.searcher import SearcherFindings
from app.schemas.synthesizer import FinalReport, ReportSection
from app.tools.base import ToolResult

logger = logging.getLogger(__name__)


# ─── System prompt ────────────────────────────────────────────────────────────
SYNTHESIZER_SYSTEM_PROMPT = """You are the Synthesizer in a multi-agent research swarm.

You receive:
- The original research question
- N Searcher findings (each with a summary, key facts, confidence)
- M fact-check results for the most important claims (with verdicts)
- A unified, numbered list of sources

Your job: write a polished final report grounded STRICTLY in the provided material.

Structure:
1. title         — short, descriptive
2. executive_summary  — 100-200 words. The MAIN takeaway. Confirmed claims only.
3. sections      — 2-6 sections covering the major research angles.
                   Each section is 2-4 paragraphs with inline [N] citations.
4. conclusion    — 80-200 words. Wrap up; acknowledge gaps if any.
5. overall_confidence — 0-100. Reflects fact-check quality + sourcing strength.

CRITICAL RULES:
- Use [N] inline citations matching the numbered source list. Every cited fact
  needs at least one source.
- NEVER invent facts not present in the findings or fact-checks.
- Use TRUST-AWARE LANGUAGE based on fact-check verdicts:
  • verdict="confirmed" → state plainly. "X is true [3]."
  • verdict="partially_confirmed" → hedge slightly. "X appears to hold, though
    some sources offer caveats [3, 5]."
  • verdict="contradicted" → flag explicitly. "Some sources claim X, but others
    contradict this [3, 5]."
  • verdict="unverifiable" → acknowledge. "Available sources do not directly
    address Y."
- For overall_confidence, weight: confirmed claims raise it, contradicted lower it,
  large unverifiable count lowers it.
"""


# ─── Internal LLM output schema ───────────────────────────────────────────────
# We exclude bibliography (we build that server-side from findings sources) and
# the credibility-counts (those are deterministic from upstream data).

class _SynthLLMOutput(BaseModel):
    title: str
    executive_summary: str = Field(..., min_length=80)
    sections: list[ReportSection] = Field(..., min_length=2, max_length=8)
    conclusion: str = Field(..., min_length=60)
    overall_confidence: int = Field(..., ge=0, le=100)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_unified_sources(findings: list[SearcherFindings]) -> list[ToolResult]:
    """
    Flatten and deduplicate sources across all findings.
    Order = encounter order. Index 0 → "[1]" in citations.
    """
    seen_urls: set[str] = set()
    unified: list[ToolResult] = []
    for f in findings:
        for s in f.sources:
            url_str = str(s.url)
            if url_str not in seen_urls:
                seen_urls.add(url_str)
                unified.append(s)
    return unified


def _format_findings_block(findings: list[SearcherFindings]) -> str:
    """Compact representation of findings for the Synthesizer prompt."""
    blocks = []
    for i, f in enumerate(findings, start=1):
        facts = "\n".join(f"  - {k}" for k in f.key_facts) or "  (no facts)"
        blocks.append(
            f"--- Finding {i} ---\n"
            f"Sub-question: {f.question}\n"
            f"Confidence: {f.confidence}\n"
            f"Summary: {f.summary}\n"
            f"Key facts:\n{facts}"
        )
    return "\n\n".join(blocks)


def _format_fact_checks_block(results: list[FactCheckResult]) -> str:
    """Compact representation of fact-check results for the prompt."""
    if not results:
        return "(no fact-checks performed)"
    blocks = []
    for fc in results:
        blocks.append(
            f"- Claim: {fc.claim}\n"
            f"  Verdict: {fc.verdict} (trust_score={fc.trust_score})\n"
            f"  Reasoning: {fc.reasoning}"
        )
    return "\n".join(blocks)


def _format_sources_block(sources: list[ToolResult]) -> str:
    """Numbered bibliography for the LLM. Index 0 → [1]."""
    return "\n\n".join(
        f"[{i+1}] {s.title}\n    URL: {s.url}\n    Snippet: {s.snippet[:300]}"
        for i, s in enumerate(sources)
    )


# ─── The agent function ───────────────────────────────────────────────────────

def synthesize_report(
    main_question: str,
    findings: list[SearcherFindings],
    fact_checks: list[FactCheckResult],
) -> FinalReport:
    """
    Run the Synthesizer (sync). Wrapped via asyncio.to_thread for use in async code.
    """
    logger.info(
        f"Synthesizer start: {len(findings)} findings, {len(fact_checks)} fact-checks"
    )

    # Build the unified bibliography ONCE — we use it both for the prompt and the report.
    unified_sources = _build_unified_sources(findings)

    user_prompt = (
        f"Research question:\n{main_question}\n\n"
        f"Findings ({len(findings)} sub-questions answered):\n\n"
        f"{_format_findings_block(findings)}\n\n"
        f"Fact-check verdicts ({len(fact_checks)} top claims):\n\n"
        f"{_format_fact_checks_block(fact_checks)}\n\n"
        f"Unified source list (use [N] in citations):\n\n"
        f"{_format_sources_block(unified_sources)}\n\n"
        "Now produce the structured final report."
    )

    result = call_llm(
        messages=[
            {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_model=_SynthLLMOutput,
        # Synthesizer benefits from a tiny bit of creativity for cleaner prose
        temperature=0.3,
    )
    output: _SynthLLMOutput = result.content

    # Server-side counters from the actual data (deterministic — no LLM hallucination risk)
    confirmed = sum(1 for fc in fact_checks if fc.verdict == "confirmed")
    contradicted = sum(1 for fc in fact_checks if fc.verdict == "contradicted")

    report = FinalReport(
        title=output.title,
        executive_summary=output.executive_summary,
        sections=output.sections,
        conclusion=output.conclusion,
        sources_cited=unified_sources,
        overall_confidence=output.overall_confidence,
        sub_questions_addressed=len(findings),
        claims_verified=len(fact_checks),
        claims_confirmed=confirmed,
        claims_contradicted=contradicted,
        llm_provider=result.provider,
        llm_model=result.model,
    )

    logger.info(
        f"Synthesizer done: {len(report.sections)} sections, "
        f"overall_confidence={report.overall_confidence}, "
        f"{len(unified_sources)} unique sources"
    )
    return report


async def synthesize_report_async(
    main_question: str,
    findings: list[SearcherFindings],
    fact_checks: list[FactCheckResult],
) -> FinalReport:
    """Async wrapper — runs the sync synthesizer in a thread."""
    return await asyncio.to_thread(synthesize_report, main_question, findings, fact_checks)
