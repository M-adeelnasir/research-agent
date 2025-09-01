"""
Fact-Checker agent — Phase 3 Batch L.

Independent claim verification:
1. Take ONE claim from a Searcher's findings.
2. Run a FRESH Tavily search using the claim as the query.
3. Show the LLM the claim + new sources, ask: confirm / contradict / ?
4. Output a structured verdict + trust score.

Multiple claims are fact-checked in parallel (asyncio.gather + Semaphore),
same pattern as Searchers. Failures don't block the report — just logged.

Phase 3 simplifications:
- Trust score is derived from verdict only (4 buckets). Phase 4 replaces this
  with a 5-dimension formula (source count, authority, agreement, recency, verdict).
- Search query = the claim itself. Phase 4 may add LLM-generated alternative phrasings
  for stronger independence.
"""

import asyncio
import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.client import call_llm
from app.schemas.fact_checker import FactCheckResult, Verdict
from app.tools.tavily_tool import tavily_search
from app.trust.scorer import compute_trust_score

logger = logging.getLogger(__name__)


# ─── Cost / concurrency caps ──────────────────────────────────────────────────
MAX_CONCURRENT_FACT_CHECKERS = 3   # keep low to avoid Groq TPM spikes
DEFAULT_MAX_CLAIMS = 5             # only fact-check the first N unique claims
SOURCES_PER_CHECK = 4              # how many fresh sources to retrieve


# ─── System prompt ────────────────────────────────────────────────────────────
FACT_CHECKER_SYSTEM_PROMPT = """You are the Fact-Checker in a multi-agent research swarm.

You receive:
- ONE specific claim (from a previous Searcher's findings)
- A NEW set of search results (from an independent search)

Your job: determine if the new evidence supports, contradicts, or fails to verify the claim.
Be SKEPTICAL. Don't confirm a claim just because the wording matches a source — check the substance.

Rules:
1. verdict — choose ONE:
   - "confirmed"           — multiple sources clearly state the claim is true
   - "partially_confirmed" — sources support PART of the claim, not all
   - "contradicted"        — at least one credible source contradicts the claim
   - "unverifiable"        — sources don't address the claim at all (off-topic)

2. supporting_indices: list of source numbers (1-based) that SUPPORT the claim.
   May be empty.

3. contradicting_indices: list of source numbers (1-based) that CONTRADICT it.
   May be empty.

4. reasoning: 1-2 sentences explaining the verdict. Cite specific evidence.

If sources contradict each other, lean toward "partially_confirmed" or "contradicted"
based on which side has more authority / more sources.
"""


# ─── Internal LLM output schema ───────────────────────────────────────────────

class _FactCheckLLMOutput(BaseModel):
    verdict: Verdict
    supporting_indices: list[int] = Field(default_factory=list)
    contradicting_indices: list[int] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=10)


# ─── Single-claim fact-check (sync) ───────────────────────────────────────────

def fact_check_one_claim(claim: str) -> FactCheckResult:
    """
    Verify ONE claim. Sync function — wrapped via asyncio.to_thread for parallelism.

    Trust score is computed by app.trust.scorer.compute_trust_score (Phase 4 Batch N)
    using a 5-dimension formula (count, authority, agreement, recency, verdict).
    """
    logger.info(f"Fact-checker start: {claim[:80]!r}")

    # 1. Fresh search using the claim as query
    sources = tavily_search(query=claim, max_results=SOURCES_PER_CHECK)

    # 2. If no sources, short-circuit with "unverifiable"
    if not sources:
        breakdown = compute_trust_score(sources=[], verdict="unverifiable")
        return FactCheckResult(
            claim=claim,
            verdict="unverifiable",
            trust_score=breakdown.total,
            score_breakdown=breakdown,
            reasoning="No search results returned for fact-check query.",
        )

    # 3. Format sources for LLM
    sources_block = "\n\n".join(
        f"[{i+1}] Title: {s.title}\nURL: {s.url}\nSnippet: {s.snippet}"
        for i, s in enumerate(sources)
    )

    user_prompt = (
        f"Claim to verify:\n{claim}\n\n"
        f"New search results (independent of the original Searcher):\n"
        f"{sources_block}\n\n"
        "Now produce your structured verdict."
    )

    # 4. Ask the LLM for a structured verdict
    result = call_llm(
        messages=[
            {"role": "system", "content": FACT_CHECKER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_model=_FactCheckLLMOutput,
    )
    output: _FactCheckLLMOutput = result.content

    # 5. Resolve indices → actual ToolResult objects (defensive against bad indices)
    supporting = [
        sources[i - 1] for i in output.supporting_indices
        if 1 <= i <= len(sources)
    ]
    contradicting = [
        sources[i - 1] for i in output.contradicting_indices
        if 1 <= i <= len(sources)
    ]

    # 6. Compute the 5-dimension trust score from ALL evidence
    #    (supporting + contradicting — both contribute to "we have evidence";
    #    the agreement dimension reflects whether they agree, via verdict)
    breakdown = compute_trust_score(
        sources=supporting + contradicting,
        verdict=output.verdict,
    )

    fc = FactCheckResult(
        claim=claim,
        verdict=output.verdict,
        trust_score=breakdown.total,
        score_breakdown=breakdown,
        supporting_sources=supporting,
        contradicting_sources=contradicting,
        reasoning=output.reasoning,
        llm_provider=result.provider,
        llm_model=result.model,
    )

    logger.info(
        f"Fact-checker done: verdict={fc.verdict} score={fc.trust_score} "
        f"breakdown=count:{breakdown.source_count} auth:{breakdown.source_authority} "
        f"agree:{breakdown.source_agreement} rec:{breakdown.recency} "
        f"vresid:{breakdown.verdict_residual} "
        f"(support={len(supporting)} contra={len(contradicting)})"
    )
    return fc


# ─── Parallel fact-check across multiple claims (async) ───────────────────────

async def _check_with_semaphore(
    claim: str,
    semaphore: asyncio.Semaphore,
) -> FactCheckResult | None:
    """Run one fact-check inside the semaphore. Returns None on crash (logged)."""
    async with semaphore:
        try:
            return await asyncio.to_thread(fact_check_one_claim, claim)
        except Exception:
            logger.exception(f"Fact-check crashed for claim: {claim[:50]!r}")
            return None


async def fact_check_all_claims(
    claims: list[str],
    max_claims: int = DEFAULT_MAX_CLAIMS,
) -> list[FactCheckResult]:
    """
    Run fact-checks on up to `max_claims` claims, in parallel.

    Returns only the successful checks (failed ones are logged and dropped).
    """
    if not claims:
        return []

    capped = claims[:max_claims]
    logger.info(
        f"Fact-Checker dispatcher: checking {len(capped)} of {len(claims)} unique claims"
    )

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_FACT_CHECKERS)
    results = await asyncio.gather(
        *[_check_with_semaphore(c, semaphore) for c in capped]
    )

    # Drop crashes (None values)
    return [r for r in results if r is not None]
