"""
Graph nodes — each is an async function: state in → partial state dict out.

Phase 3 Batch K: 3 nodes + 1 routing function for the Critic loop.

Flow per round:
    planner → dispatcher → critic → (loop back to dispatcher OR END)

State accumulation rule:
- findings/failures/elapsed/counts ACCUMULATE across rounds (concat, sum)
- pending_sub_questions REPLACES each round (it's the "next round's work")
- critic_iterations INCREMENTS only when critic triggers a loop
"""

import asyncio
import logging

from app.agents.critic import critic_review_async
from app.agents.fact_checker import fact_check_all_claims
from app.agents.orchestrator import orchestrate
from app.agents.planner import plan_research
from app.agents.synthesizer import synthesize_report_async
from app.graph.state import SessionState
from app.schemas.planner import ResearchPlan
from app.tools.browser_tool import enrich_sources_with_full_content
from app.trust.citation_verifier import verify_report_citations

logger = logging.getLogger(__name__)


# ─── Hard cap on Critic feedback loops ─────────────────────────────────────────
# After this many follow-up rounds, force termination regardless of Critic's verdict.
# Prevents runaway loops if the Critic keeps saying "needs more research."
MAX_CRITIC_ROUNDS = 2


# ─── planner_node ──────────────────────────────────────────────────────────────
async def planner_node(state: SessionState) -> dict:
    """
    Run the Planner. Initializes the loop bookkeeping fields.
    """
    query = state["query"]
    logger.info(f"[graph] planner_node start — query={query!r}")

    plan = await asyncio.to_thread(plan_research, query=query)

    logger.info(f"[graph] planner_node done — {len(plan.sub_questions)} sub-questions")
    return {
        "plan": plan,
        # Loop bookkeeping — initialize fresh
        "pending_sub_questions": list(plan.sub_questions),
        "critic_iterations": 0,
        # Initialize accumulators to empty (otherwise dispatcher would see None)
        "findings": [],
        "failures": [],
        "elapsed_seconds": 0.0,
        "success_count": 0,
        "failure_count": 0,
    }


# ─── searcher_dispatcher_node ──────────────────────────────────────────────────
async def searcher_dispatcher_node(state: SessionState) -> dict:
    """
    Run a parallel research round on whatever is in `pending_sub_questions`.
    Accumulates findings/failures across rounds.
    """
    pending = state.get("pending_sub_questions", [])
    if not pending:
        # No work — shouldn't happen normally (the conditional edge would have routed to END)
        logger.warning("[graph] searcher_dispatcher_node called with no pending sub-questions")
        return {}

    iteration = state.get("critic_iterations", 0)
    logger.info(
        f"[graph] searcher_dispatcher_node start — round={iteration + 1}, "
        f"{len(pending)} sub-questions"
    )

    # Build a per-round plan with just the pending sub-questions.
    # Reuses metadata from the original plan (main_question, hypothesis).
    original_plan = state["plan"]
    round_plan = ResearchPlan(
        main_question=original_plan.main_question,
        hypothesis=original_plan.hypothesis,
        sub_questions=pending,
        estimated_complexity=original_plan.estimated_complexity,
        llm_provider=original_plan.llm_provider,
        llm_model=original_plan.llm_model,
    )

    result = await orchestrate(plan=round_plan)

    # Accumulate — read existing state, append/sum new
    existing_findings = state.get("findings", [])
    existing_failures = state.get("failures", [])
    existing_elapsed = state.get("elapsed_seconds", 0.0)
    existing_success = state.get("success_count", 0)
    existing_failure = state.get("failure_count", 0)

    logger.info(
        f"[graph] searcher_dispatcher_node done — "
        f"+{result.success_count} ok, +{result.failure_count} failed in {result.elapsed_seconds}s"
    )
    return {
        "findings": existing_findings + list(result.findings),
        "failures": existing_failures + list(result.failures),
        "elapsed_seconds": round(existing_elapsed + result.elapsed_seconds, 2),
        "success_count": existing_success + result.success_count,
        "failure_count": existing_failure + result.failure_count,
        "parallel_searchers": result.parallel_searchers,
    }


# ─── critic_node ───────────────────────────────────────────────────────────────
async def critic_node(state: SessionState) -> dict:
    """
    Run the Critic. Decides whether to loop back for more research or stop.

    Termination conditions (any of these → stop):
    - Critic verdict is 'sufficient' or 'insufficient' (not 'needs_more_research')
    - critic_iterations has reached MAX_CRITIC_ROUNDS
    - Critic returned no follow-up sub-questions
    """
    plan = state["plan"]
    findings = state.get("findings", [])
    iterations = state.get("critic_iterations", 0)

    logger.info(f"[graph] critic_node start — round {iterations + 1}, reviewing {len(findings)} findings")

    review = await critic_review_async(plan=plan, findings=findings)

    # Decide whether to loop
    will_continue = (
        review.overall_quality == "needs_more_research"
        and iterations < MAX_CRITIC_ROUNDS
        and len(review.follow_up_sub_questions) > 0
    )

    if will_continue:
        logger.info(
            f"[graph] critic_node → LOOP. Triggering round {iterations + 2} with "
            f"{len(review.follow_up_sub_questions)} follow-up sub-questions."
        )
        return {
            "critic_review": review,
            "critic_iterations": iterations + 1,
            "pending_sub_questions": list(review.follow_up_sub_questions),
        }
    else:
        # Log why we're stopping (for debugging)
        reason = (
            "quality=sufficient/insufficient" if review.overall_quality != "needs_more_research"
            else "max iterations reached" if iterations >= MAX_CRITIC_ROUNDS
            else "critic returned no follow-ups"
        )
        logger.info(f"[graph] critic_node → END. Reason: {reason}")
        return {
            "critic_review": review,
            "critic_iterations": iterations,
            "pending_sub_questions": [],  # signals "we're done" to the routing function
        }


# ─── fact_checker_node ─────────────────────────────────────────────────────────
async def fact_checker_node(state: SessionState) -> dict:
    """
    Run the Fact-Checker on the top-N unique claims from all findings.

    Runs AFTER the Critic loop terminates. Doesn't change findings; just adds
    fact_check_results — a parallel list of verdicts + trust scores.
    """
    findings = state.get("findings", [])

    # Flatten all key_facts across all findings, deduped (preserving order)
    all_claims: list[str] = []
    seen: set[str] = set()
    for f in findings:
        for fact in f.key_facts:
            if fact and fact not in seen:
                seen.add(fact)
                all_claims.append(fact)

    if not all_claims:
        logger.info("[graph] fact_checker_node — no claims to check, skipping")
        return {"fact_check_results": []}

    logger.info(
        f"[graph] fact_checker_node start — {len(all_claims)} unique claims, "
        f"will check up to top 5"
    )

    results = await fact_check_all_claims(all_claims, max_claims=5)

    # Summary log
    confirmed = sum(1 for r in results if r.verdict == "confirmed")
    partial = sum(1 for r in results if r.verdict == "partially_confirmed")
    contradicted = sum(1 for r in results if r.verdict == "contradicted")
    unverifiable = sum(1 for r in results if r.verdict == "unverifiable")

    logger.info(
        f"[graph] fact_checker_node done — checked {len(results)}: "
        f"{confirmed} confirmed, {partial} partial, {contradicted} contradicted, "
        f"{unverifiable} unverifiable"
    )
    return {"fact_check_results": results}


# ─── synthesizer_node ─────────────────────────────────────────────────────────
async def synthesizer_node(state: SessionState) -> dict:
    """
    Run the Synthesizer to produce the final report.

    Runs AFTER fact_checker. The terminal node before END.
    """
    plan = state["plan"]
    findings = state.get("findings", [])
    fact_checks = state.get("fact_check_results", [])

    logger.info(
        f"[graph] synthesizer_node start — synthesizing from "
        f"{len(findings)} findings + {len(fact_checks)} fact-checks"
    )

    report = await synthesize_report_async(
        main_question=plan.main_question,
        findings=findings,
        fact_checks=fact_checks,
    )

    logger.info(
        f"[graph] synthesizer_node done — {len(report.sections)} sections, "
        f"overall_confidence={report.overall_confidence}"
    )
    return {"final_report": report}


# ─── browser_worker_node ──────────────────────────────────────────────────────
async def browser_worker_node(state: SessionState) -> dict:
    """
    Enrich the final report's sources_cited with full page content.

    Runs AFTER synthesizer (we know which sources matter) and BEFORE
    citation_verifier (which benefits from richer source text).

    On any fetch failure, sources keep their original snippet — no regression.
    """
    report = state.get("final_report")
    if report is None:
        logger.warning("[graph] browser_worker_node — no final_report in state, skipping")
        return {}

    if not report.sources_cited:
        logger.info("[graph] browser_worker_node — no sources cited, skipping")
        return {}

    logger.info(
        f"[graph] browser_worker_node start — enriching "
        f"{len(report.sources_cited)} cited sources"
    )

    enriched_sources = await enrich_sources_with_full_content(report.sources_cited)

    # Build a new FinalReport with the enriched sources. Pydantic's model_copy
    # gives us back a new immutable object with sources_cited replaced.
    updated_report = report.model_copy(update={"sources_cited": enriched_sources})

    enriched_count = sum(1 for s in enriched_sources if s.full_content)
    logger.info(
        f"[graph] browser_worker_node done — {enriched_count}/"
        f"{len(enriched_sources)} sources now have full_content"
    )
    return {"final_report": updated_report}


# ─── citation_verifier_node ───────────────────────────────────────────────────
async def citation_verifier_node(state: SessionState) -> dict:
    """
    Verify [N] citations in the final report using embedding similarity.

    Runs AFTER synthesizer. Reads state["final_report"], computes warnings,
    returns an updated FinalReport with citation_warnings populated.
    """
    report = state.get("final_report")
    if report is None:
        logger.warning("[graph] citation_verifier_node — no final_report in state, skipping")
        return {}

    logger.info(
        f"[graph] citation_verifier_node start — verifying citations in "
        f"{len(report.sections)} sections, {len(report.sources_cited)} sources"
    )

    # The verifier is sync (CPU-bound: regex + embeddings + cosine math)
    warnings = await asyncio.to_thread(verify_report_citations, report)

    # Pydantic copy-with-update — keeps the rest of the report intact
    updated_report = report.model_copy(update={"citation_warnings": warnings})

    very_weak = sum(1 for w in warnings if w.severity == "very_weak")
    logger.info(
        f"[graph] citation_verifier_node done — {len(warnings)} warnings "
        f"({very_weak} very_weak / likely hallucinated)"
    )
    return {"final_report": updated_report}


# ─── Conditional edge — decides what runs after critic ────────────────────────
def route_after_critic(state: SessionState) -> str:
    """
    Routing function for the conditional edge after critic_node.

    Returns the name of the next node to run.
    Updated in Batch L: when the Critic loop terminates, we no longer go to END;
    we go to fact_checker which then goes to END.
    """
    pending = state.get("pending_sub_questions", [])
    if pending:
        return "searcher_dispatcher"  # loop back for another research round
    return "fact_checker"             # done researching → verify the claims
