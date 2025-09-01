"""
Critic agent — Phase 3 Batch J.

Adversarial reviewer. Takes the ResearchPlan + SearcherFindings, identifies gaps
and contradictions, and proposes follow-up sub-questions if needed.

Why this matters:
- Without a Critic, Searcher output is accepted as final — junior-quality.
- With a Critic, the system iteratively self-corrects — senior-quality.
- The Critic is what turns "search results" into "research."

In Batch K we'll wire this into a LangGraph cycle (max 2 rounds).
For now, it's a plain async function we can test standalone.
"""

import asyncio
import logging

from app.llm.client import call_llm
from app.schemas.critic import CriticReview, Gap
from app.schemas.planner import ResearchPlan, SubQuestion
from app.schemas.searcher import SearcherFindings
from pydantic import BaseModel, Field
from typing import Literal

logger = logging.getLogger(__name__)


# ─── System prompt ────────────────────────────────────────────────────────────
CRITIC_SYSTEM_PROMPT = """You are the Critic in a multi-agent research swarm.

You receive:
- The original main question
- The Planner's hypothesis
- The findings from N Searchers (each Searcher answered one sub-question)

Your job: be a HARSH but FAIR adversarial reviewer. Find what's wrong with the
current research, and decide if another round is needed.

Look for:
- Gaps: angles of the main question that no Searcher explored
- Contradictions: findings that disagree with each other unexplained
- Weak sourcing: claims supported by only 1 source, or low-quality sources
- Confidence drops: Searchers that returned 'medium' or 'low' confidence
- Missing perspectives: e.g., critical view, opposing view, recent updates

Rules:
1. gaps_found: list 0-8 specific gaps. Each must be concrete ("findings don't address
   pricing" — NOT "could be more thorough"). Skip if findings are genuinely great.

2. follow_up_sub_questions: 0-3 NEW sub-questions to fill the MOST important gaps.
   Use the same shape as the Planner's sub-questions: question, type, tool_routing,
   priority. Currently available tool: "tavily" only.

3. overall_quality:
   - "sufficient"          — findings cover the main question; no follow-ups needed
   - "needs_more_research" — important gaps exist; 1-3 follow-ups would help
   - "insufficient"        — too much missing; major re-research needed

4. reasoning: 2-3 sentences explaining your verdict.

DO NOT propose follow-ups just to look thorough. If findings are good, say so.
"""


# ─── Internal LLM output schema ───────────────────────────────────────────────
# We exclude telemetry; we set those after the LLM call.

class _CriticLLMOutput(BaseModel):
    gaps_found: list[Gap] = Field(default_factory=list, max_length=8)
    follow_up_sub_questions: list[SubQuestion] = Field(default_factory=list, max_length=3)
    overall_quality: Literal["sufficient", "needs_more_research", "insufficient"]
    reasoning: str = Field(..., min_length=20)


# ─── The agent function ───────────────────────────────────────────────────────

def _format_findings_for_prompt(findings: list[SearcherFindings]) -> str:
    """Compact representation of findings for the Critic prompt."""
    blocks = []
    for i, f in enumerate(findings, start=1):
        facts_text = "\n".join(f"  - {fact}" for fact in f.key_facts) or "  (no facts extracted)"
        blocks.append(
            f"--- Finding {i} ---\n"
            f"Sub-question: {f.question}\n"
            f"Confidence: {f.confidence}\n"
            f"Summary: {f.summary}\n"
            f"Key facts:\n{facts_text}\n"
            f"Sources: {len(f.sources)} cited"
        )
    return "\n\n".join(blocks)


def critic_review(plan: ResearchPlan, findings: list[SearcherFindings]) -> CriticReview:
    """
    Run the Critic agent (sync).

    Args:
        plan: the original ResearchPlan from the Planner.
        findings: list of SearcherFindings from the latest research round.

    Returns:
        CriticReview with gaps, follow-ups, quality verdict, reasoning.
    """
    logger.info(f"Critic start: reviewing {len(findings)} findings")

    findings_block = _format_findings_for_prompt(findings)

    user_prompt = (
        f"Main question: {plan.main_question}\n\n"
        f"Hypothesis: {plan.hypothesis}\n\n"
        f"Findings ({len(findings)} sub-questions answered):\n\n"
        f"{findings_block}\n\n"
        "Now produce your structured critique."
    )

    result = call_llm(
        messages=[
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_model=_CriticLLMOutput,
    )

    output: _CriticLLMOutput = result.content

    review = CriticReview(
        gaps_found=output.gaps_found,
        follow_up_sub_questions=output.follow_up_sub_questions,
        overall_quality=output.overall_quality,
        reasoning=output.reasoning,
        llm_provider=result.provider,
        llm_model=result.model,
    )

    logger.info(
        f"Critic done: {len(review.gaps_found)} gaps, "
        f"{len(review.follow_up_sub_questions)} follow-ups, "
        f"quality={review.overall_quality}"
    )
    return review


async def critic_review_async(plan: ResearchPlan, findings: list[SearcherFindings]) -> CriticReview:
    """Async wrapper — runs the sync critic in a thread for use from async code."""
    return await asyncio.to_thread(critic_review, plan, findings)
