"""
Pydantic schemas for the Fact-Checker agent.

The Fact-Checker takes a single claim from the Searchers' findings and
independently verifies it via a fresh search. Outputs a verdict + trust score.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.tools.base import ToolResult
from app.trust.scorer import TrustScoreBreakdown


# Four possible outcomes of a fact-check.
Verdict = Literal[
    "confirmed",            # multiple sources clearly support the claim
    "partially_confirmed",  # sources support PART of the claim
    "contradicted",         # at least one credible source contradicts
    "unverifiable",         # sources don't address the claim
]


class FactCheckResult(BaseModel):
    """One independent verification of one claim."""

    claim: str = Field(..., description="The claim that was fact-checked.")

    verdict: Verdict = Field(
        ...,
        description="Confirmed / partially_confirmed / contradicted / unverifiable.",
    )

    trust_score: int = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "0-100 confidence in the claim's accuracy. "
            "Phase 4: computed by the 5-dimension formula in app.trust.scorer."
        ),
    )

    score_breakdown: TrustScoreBreakdown | None = Field(
        default=None,
        description=(
            "Per-dimension contributions to trust_score. "
            "Lets you defend ANY score: 'this got 91 because 4 high-authority "
            "sources confirmed it, all reasonably recent.'"
        ),
    )

    supporting_sources: list[ToolResult] = Field(
        default_factory=list,
        description="Sources from the FRESH search that support the claim.",
    )

    contradicting_sources: list[ToolResult] = Field(
        default_factory=list,
        description="Sources from the FRESH search that contradict the claim.",
    )

    reasoning: str = Field(
        ...,
        min_length=10,
        description="1-2 sentence explanation of the verdict.",
    )

    # Telemetry
    llm_provider: str = ""
    llm_model: str = ""
