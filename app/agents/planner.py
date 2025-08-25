"""
Planner agent — Phase 2 Batch E.

Decomposes a user research query into focused sub-questions with tool routing.

The Planner does NOT search the web. It only thinks about what should be researched.
The Orchestrator (Batch F) will dispatch Searchers to actually answer the sub-questions.

Why a separate Planner?
- Different model can be used (we'd use a "thinker" model — gpt-4o or llama-3.3 70b)
- Generates the strategy ONCE up front, instead of letting Searchers improvise
- Decoupling = each agent stays focused on one job (the core swarm principle)
"""

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.client import call_llm
from app.schemas.planner import ResearchPlan, SubQuestion

logger = logging.getLogger(__name__)


# ─── System prompt ────────────────────────────────────────────────────────────
PLANNER_SYSTEM_PROMPT = """You are the Planner in a multi-agent research swarm.

Your job: take a user's research query and break it into focused sub-questions
that specialized Searcher agents can answer independently in parallel.

Rules:
1. Generate 2-8 sub-questions:
   - 2-3 for simple factual queries
   - 3-5 for moderate research (most cases)
   - 6-8 for complex multi-domain investigations

2. Each sub-question must be:
   - Answerable INDEPENDENTLY (no dependencies on other sub-questions)
   - Specific and focused (not "tell me everything about X")
   - Researchable via web/academic/code search

3. Classify each sub-question's type:
   - "academic"        — needs scientific papers, peer-reviewed sources
   - "current_events"  — needs recent news, current data, prices, statistics
   - "technical"       — needs code, docs, technical specs, APIs
   - "general"         — encyclopedia/reference style answer

4. Assign tools per sub-question. Currently AVAILABLE tools:
   - "tavily" — general web search (use this for now)

   Tools defined but NOT YET WIRED: serper, exa, arxiv, github.
   For now, only use "tavily" in tool_routing. We'll enable the others soon.

5. hypothesis: ONE sentence about what findings will likely show.
   Keep it neutral — guides synthesis later, doesn't bias Searchers.

6. estimated_complexity:
   - "simple"   — 2-3 sub-questions sufficient
   - "moderate" — 3-5 sub-questions
   - "complex"  — 6-8 sub-questions, multi-domain investigation
"""


# ─── Internal LLM output schema ───────────────────────────────────────────────
# We exclude main_question from what the LLM produces. We set it ourselves to
# guarantee it matches the user's original query verbatim (no LLM rewording).

class _PlannerLLMOutput(BaseModel):
    hypothesis: str = Field(..., min_length=10)
    sub_questions: list[SubQuestion] = Field(..., min_length=1, max_length=8)
    estimated_complexity: Literal["simple", "moderate", "complex"]


# ─── The agent function ───────────────────────────────────────────────────────

def plan_research(query: str) -> ResearchPlan:
    """
    Run the Planner agent.

    Args:
        query: the user's research question, verbatim.

    Returns:
        ResearchPlan with hypothesis, sub-questions, complexity, and telemetry.
    """
    logger.info(f"Planner start: {query!r}")

    result = call_llm(
        messages=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": f"Research query:\n{query}"},
        ],
        response_model=_PlannerLLMOutput,
    )

    output: _PlannerLLMOutput = result.content

    plan = ResearchPlan(
        main_question=query,
        hypothesis=output.hypothesis,
        sub_questions=output.sub_questions,
        estimated_complexity=output.estimated_complexity,
        llm_provider=result.provider,
        llm_model=result.model,
    )

    logger.info(
        f"Planner produced {len(plan.sub_questions)} sub-questions, "
        f"complexity={plan.estimated_complexity}"
    )
    return plan
