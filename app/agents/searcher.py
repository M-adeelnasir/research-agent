"""
Searcher agent — Phase 1.

This is the simplest possible "research agent":
1. Run a Tavily web search for a question.
2. Send the question + the search results to an LLM.
3. The LLM returns a structured summary, key facts, and a confidence level.

In Phase 2 we'll have many of these running in parallel under an Orchestrator.
"""

import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.llm.client import call_llm
from app.schemas.searcher import SearcherFindings
from app.tools.tavily_tool import tavily_search

logger = logging.getLogger(__name__)


# ─── System prompt ────────────────────────────────────────────────────────────
# This is the persona + rules we hand the LLM every time. It defines the agent.

SEARCHER_SYSTEM_PROMPT = """You are a research assistant working as part of a multi-agent system.

You are given ONE research question and a numbered list of web search results.

Your job: produce a structured response based STRICTLY on the provided sources.

Rules:
1. summary: 150-400 words. Cite sources inline using [1], [2] etc. matching the source list. Synthesize across sources rather than paraphrasing one.
2. key_facts: 0-8 specific factual claims, each supported by at least one source.
   - When sources DO address the question: produce 3-8 facts.
   - When sources DON'T address the question (off-topic, irrelevant): return an EMPTY list and explain in the summary.
   - NEVER fabricate facts to fill this list.
3. confidence:
   - "high"   — multiple authoritative sources clearly answer the question
   - "medium" — sources partially answer, or some inference is needed
   - "low"    — sources are insufficient, contradictory, or off-topic (key_facts will usually be empty here)
4. NEVER invent facts that are not in the sources. If the sources don't answer the question, say so honestly in the summary, return empty key_facts, and set confidence to "low".
"""


# ─── Internal LLM output schema ───────────────────────────────────────────────
# What the LLM must produce. We then combine this with the Tavily sources to
# build the final SearcherFindings (the LLM never sees ToolResult internals).

class _SearcherLLMOutput(BaseModel):
    summary: str = Field(
        ...,
        min_length=50,
        description="150-400 word synthesis with [N] inline citations.",
    )
    key_facts: list[str] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "0-8 factual claims grounded in the sources. "
            "MAY BE EMPTY when sources don't address the question — "
            "do not fabricate facts to fill this list."
        ),
    )
    confidence: Literal["high", "medium", "low"]


# ─── The agent function ───────────────────────────────────────────────────────

def search_and_summarize(question: str, max_results: int = 5) -> SearcherFindings:
    """
    Run one Searcher agent: search + summarize.

    Args:
        question: a single research question (e.g. "Who invented Python?")
        max_results: how many search results to fetch (default 5)

    Returns:
        SearcherFindings — structured summary + sources + confidence
    """
    logger.info(f"Searcher start: {question!r}")

    # 1. Run the search
    sources = tavily_search(query=question, max_results=max_results)

    # 2. If no sources, short-circuit (don't waste an LLM call)
    if not sources:
        logger.warning("Tavily returned 0 results — returning low-confidence empty result")
        return SearcherFindings(
            question=question,
            summary="No search results were returned for this question. Cannot answer.",
            key_facts=[],
            sources=[],
            confidence="low",
        )

    # 3. Format the sources block for the LLM prompt
    sources_block = "\n\n".join(
        f"[{i+1}] Title: {s.title}\nURL: {s.url}\nSnippet: {s.snippet}"
        for i, s in enumerate(sources)
    )

    user_prompt = (
        f"Research question:\n{question}\n\n"
        f"Sources:\n{sources_block}\n\n"
        "Now produce your structured response."
    )

    # 4. Call the LLM with structured output enforcement (instructor)
    result = call_llm(
        messages=[
            {"role": "system", "content": SEARCHER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_model=_SearcherLLMOutput,
    )

    llm_output: _SearcherLLMOutput = result.content

    # 5. Combine LLM output + raw sources into final findings
    findings = SearcherFindings(
        question=question,
        summary=llm_output.summary,
        key_facts=llm_output.key_facts,
        sources=sources,
        confidence=llm_output.confidence,
        llm_provider=result.provider,
        llm_model=result.model,
    )

    logger.info(
        f"Searcher done: {len(findings.key_facts)} facts, "
        f"confidence={findings.confidence}, provider={findings.llm_provider}"
    )
    return findings
