"""
Pydantic schemas for the Orchestrator.

The Orchestrator takes a ResearchPlan, runs N parallel Searchers, and returns
all findings + telemetry about the run (elapsed time, success/failure counts).
"""

from pydantic import BaseModel, Field

from app.schemas.planner import ResearchPlan
from app.schemas.searcher import SearcherFindings


class SearcherFailure(BaseModel):
    """Info about a Searcher that crashed (so we can debug without losing the rest)."""
    sub_question_id: str
    sub_question: str
    error_type: str
    error_message: str


class OrchestrationResult(BaseModel):
    """Output of one full Planner → parallel-Searchers run."""

    plan: ResearchPlan
    findings: list[SearcherFindings] = Field(default_factory=list)
    failures: list[SearcherFailure] = Field(default_factory=list)

    # Telemetry
    elapsed_seconds: float
    success_count: int
    failure_count: int
    parallel_searchers: int  # how many ran simultaneously (informational)
