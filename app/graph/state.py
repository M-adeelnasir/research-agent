"""
SessionState — the data that flows through the LangGraph for one research session.

How LangGraph state works:
- Each node receives the FULL current state.
- Each node returns a PARTIAL state (a dict with only the keys it changed/added).
- LangGraph merges those partial returns into the full state automatically.
- `total=False` on TypedDict means every key is optional — required for partial updates.

Phase 3 Batch K: state now supports the Critic loop:
- pending_sub_questions: drives the searcher_dispatcher each round
- critic_iterations: hard cap on how many critic rounds we allow
- critic_review: the latest Critic output
- findings/failures: ACCUMULATED across all rounds (not overwritten)
"""

from typing import TypedDict

from app.schemas.critic import CriticReview
from app.schemas.fact_checker import FactCheckResult
from app.schemas.orchestrator import SearcherFailure
from app.schemas.planner import ResearchPlan, SubQuestion
from app.schemas.searcher import SearcherFindings
from app.schemas.synthesizer import FinalReport


class SessionState(TypedDict, total=False):
    """All keys are optional — nodes only fill in what they produce."""

    # Inputs (set by the caller before graph.ainvoke())
    query: str

    # Set by planner_node
    plan: ResearchPlan

    # ─── Cycle control (Batch K) ──────────────────────────────────────────────
    # The list of sub-questions waiting to be researched in the NEXT round.
    # - planner_node: sets this to plan.sub_questions
    # - searcher_dispatcher_node: reads and runs them, doesn't modify
    # - critic_node: replaces with follow-ups (loop) OR clears (END)
    pending_sub_questions: list[SubQuestion]

    # How many follow-up rounds the Critic has already triggered.
    # - planner_node: sets to 0
    # - critic_node: increments only when triggering another loop
    critic_iterations: int

    # Latest Critic review (overwritten each round, only the LAST is kept)
    critic_review: CriticReview

    # ─── Accumulated outputs (across all rounds) ──────────────────────────────
    findings: list[SearcherFindings]
    failures: list[SearcherFailure]
    elapsed_seconds: float
    success_count: int
    failure_count: int

    # ─── Per-round telemetry (overwritten each round) ─────────────────────────
    parallel_searchers: int

    # ─── Set by fact_checker_node (Batch L) ───────────────────────────────────
    fact_check_results: list[FactCheckResult]

    # ─── Set by synthesizer_node (Batch M) ────────────────────────────────────
    final_report: FinalReport
