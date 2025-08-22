"""
Pydantic schemas for the LLM-as-Judge agent.

The Judge takes (question, expected_topics, expected_facts, answer) and
produces a structured score we can aggregate across many evals.
"""

from typing import Literal

from pydantic import BaseModel, Field


class TopicCoverage(BaseModel):
    """Per-topic verdict from the Judge."""

    topic: str = Field(..., description="One expected topic from the rubric.")
    covered: Literal["yes", "partial", "no"] = Field(
        ...,
        description=(
            "'yes'     — answer clearly addresses this topic\n"
            "'partial' — answer mentions but doesn't fully cover\n"
            "'no'      — answer misses this topic"
        ),
    )


class JudgeScore(BaseModel):
    """Structured score of one (question, answer) pair."""

    accuracy_score: int = Field(
        ...,
        ge=1,
        le=10,
        description=(
            "1-10. Are the claims correct? "
            "1 = many errors, 5 = mixed, 10 = all correct."
        ),
    )

    completeness_score: int = Field(
        ...,
        ge=1,
        le=10,
        description=(
            "1-10. How well does it cover the expected topics? "
            "1 = missed everything, 5 = half covered, 10 = all covered well."
        ),
    )

    citation_quality_score: int = Field(
        ...,
        ge=1,
        le=10,
        description=(
            "1-10. Does the answer cite sources? Are citations sensible? "
            "1 = no citations, 5 = some, 10 = well-cited throughout."
        ),
    )

    topic_coverage: list[TopicCoverage] = Field(
        ...,
        description="Per-topic verdict — one entry per expected_topic.",
    )

    reasoning: str = Field(
        ...,
        min_length=20,
        description="2-3 sentences explaining the scores.",
    )

    # Telemetry
    llm_provider: str = ""
    llm_model: str = ""
