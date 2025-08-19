"""
Pydantic schemas for the Searcher agent.

SearcherFindings is what one Searcher returns after researching ONE question.
Later phases will add SubQuestion, ResearchPlan, CriticReview, etc.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.tools.base import ToolResult


class SearcherFindings(BaseModel):
    """Output of one Searcher agent invocation."""

    question: str = Field(..., description="The question this Searcher was asked.")

    summary: str = Field(
        ...,
        description="Synthesized 150-400 word answer with [N] inline citations.",
    )

    key_facts: list[str] = Field(
        default_factory=list,
        description="3-8 bullet-point factual claims, each backed by a source.",
    )

    sources: list[ToolResult] = Field(
        default_factory=list,
        description="Raw search results that were given to the LLM.",
    )

    confidence: Literal["high", "medium", "low"] = Field(
        ...,
        description="LLM's self-assessed confidence given the source quality.",
    )

    # Telemetry — useful for debugging and trust scoring later
    llm_provider: str = ""  # "groq" or "openai"
    llm_model: str = ""  # e.g. "llama-3.3-70b-versatile"
