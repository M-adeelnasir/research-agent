"""
Pydantic schemas for the Planner agent.

The Planner takes a user query and produces a ResearchPlan: a list of focused
sub-questions plus tool routing recommendations.

These schemas are also re-used in Batch F (Orchestrator) and onwards.
"""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

# --- Tool routing options -----------------------------------------------------
# As we build more tools, expand this Literal. The Planner can only recommend
# what's listed here; instructor enforces it.
ToolName = Literal["tavily", "serper", "exa", "arxiv", "github"]

SubQuestionType = Literal[
    "academic",         # research papers, peer-reviewed sources
    "current_events",   # news, recent data
    "technical",        # code, docs, specs
    "general",          # encyclopedia / reference style
]


class SubQuestion(BaseModel):
    """One focused, independently-answerable research question."""

    id: str = Field(default_factory=lambda: f"sq_{uuid4().hex[:8]}")
    question: str = Field(..., description="A specific, researchable question.")
    type: SubQuestionType = Field(..., description="Category — informs tool routing.")
    tool_routing: list[ToolName] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Which tools should answer this sub-question.",
    )
    priority: int = Field(
        default=2,
        ge=1,
        le=3,
        description="1=must-answer, 2=normal, 3=nice-to-have.",
    )


class ResearchPlan(BaseModel):
    """The Planner's full output — what we hand to the Orchestrator."""

    main_question: str = Field(..., description="The user's original query verbatim.")
    hypothesis: str = Field(
        ...,
        description="One-sentence neutral expectation of what findings will show.",
    )
    sub_questions: list[SubQuestion] = Field(
        ...,
        min_length=1,
        max_length=8,
        description=(
            "1–8 independent sub-questions to investigate in parallel. "
            "Most queries produce 3–5; very simple queries may produce 1; "
            "complex multi-dimensional queries may produce 6–8."
        ),
    )
    estimated_complexity: Literal["simple", "moderate", "complex"]

    # Telemetry
    llm_provider: str = ""
    llm_model: str = ""
