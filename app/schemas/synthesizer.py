"""
Pydantic schemas for the Synthesizer agent.

The Synthesizer takes all findings + fact-check results and produces a
polished final report with inline [N] citations and an overall confidence score.

Phase 4 Batch O adds CitationWarning — flags weak/hallucinated citations
detected by the citation_verifier_node via embedding similarity.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.tools.base import ToolResult


class CitationWarning(BaseModel):
    """A flagged [N] citation where the source doesn't strongly support the surrounding claim."""

    citation_number: int = Field(..., ge=1, description="The N in the [N] citation.")
    section_heading: str = Field(..., description="Which section the citation appeared in.")
    surrounding_text: str = Field(..., description="Sentence containing the citation.")
    cited_source_url: str = Field(..., description="URL of the source that was cited.")
    cited_source_title: str = Field(..., description="Title of the source that was cited.")
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between the claim and the source snippet (0-1).",
    )
    severity: Literal["weak", "very_weak"] = Field(
        ...,
        description="'weak' = sim<0.7. 'very_weak' = sim<0.5 — likely hallucinated.",
    )


class ReportSection(BaseModel):
    """One section of the final report — usually addresses one research angle."""

    heading: str = Field(..., min_length=3, description="Short section title.")
    content: str = Field(
        ...,
        min_length=80,
        description="2-4 paragraphs. Use [N] for inline citations.",
    )


class FinalReport(BaseModel):
    """The Synthesizer's output — what the user actually consumes."""

    title: str = Field(..., min_length=5)

    executive_summary: str = Field(
        ...,
        min_length=80,
        description="100-200 word overview. Highest-trust claims only.",
    )

    sections: list[ReportSection] = Field(
        ...,
        min_length=2,
        max_length=8,
        description="2-8 sections covering the research angles.",
    )

    conclusion: str = Field(
        ...,
        min_length=60,
        description="80-200 word wrap-up. Acknowledge gaps and uncertainties.",
    )

    sources_cited: list[ToolResult] = Field(
        default_factory=list,
        description="Unified, deduped bibliography. Index = the [N] in citations.",
    )

    overall_confidence: int = Field(
        ...,
        ge=0,
        le=100,
        description="0-100 — how reliable the report is overall, given fact-checks.",
    )

    # Credibility signals derived from upstream agents
    sub_questions_addressed: int = 0
    claims_verified: int = 0
    claims_confirmed: int = 0
    claims_contradicted: int = 0

    # Phase 4 Batch O — populated by citation_verifier_node, NOT the Synthesizer LLM
    citation_warnings: list[CitationWarning] = Field(
        default_factory=list,
        description=(
            "Citations whose source doesn't strongly match the claim. "
            "Empty = all citations look good. Non-empty = the LLM may have "
            "hallucinated which source backs which claim."
        ),
    )

    # Telemetry
    llm_provider: str = ""
    llm_model: str = ""
