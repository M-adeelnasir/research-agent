"""
Pydantic schemas for the Critic agent.

The Critic reviews findings against the original plan, finds gaps,
and proposes follow-up sub-questions for another research round.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.planner import SubQuestion


class Gap(BaseModel):
    """One specific weakness in the current findings."""

    description: str = Field(
        ...,
        description="What's missing, weak, or contradictory in the findings.",
    )
    severity: Literal["low", "medium", "high"] = Field(
        ...,
        description="How critical is this gap for answering the main question?",
    )


class CriticReview(BaseModel):
    """The Critic's full assessment of one research round."""

    gaps_found: list[Gap] = Field(
        default_factory=list,
        max_length=8,
        description="Specific gaps in the current findings (may be empty if findings are great).",
    )

    follow_up_sub_questions: list[SubQuestion] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "0-3 NEW sub-questions to fill the most important gaps. "
            "Empty list means no further research needed."
        ),
    )

    overall_quality: Literal["sufficient", "needs_more_research", "insufficient"] = Field(
        ...,
        description=(
            "'sufficient'           — findings answer the main question well\n"
            "'needs_more_research'  — important gaps exist; another round helps\n"
            "'insufficient'         — major gaps; report can't be written from this"
        ),
    )

    reasoning: str = Field(
        ...,
        min_length=20,
        description="2-3 sentence explanation of the assessment.",
    )

    # Telemetry
    llm_provider: str = ""
    llm_model: str = ""
