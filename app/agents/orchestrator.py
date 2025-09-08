"""
Orchestrator agent — Phase 2 Batch F.

Takes a ResearchPlan from the Planner, dispatches one Searcher per sub-question
in parallel using asyncio, and returns merged findings.

Why this is fast:
- Each Searcher does sync IO (HTTP to Tavily + HTTP to LLM).
- asyncio.to_thread() runs that sync IO in background threads.
- asyncio.gather() runs all of them concurrently.
- A semaphore caps the number running simultaneously, preventing rate-limit storms.

Failure handling:
- If one Searcher crashes, the others continue.
- Failures are captured in OrchestrationResult.failures (don't fail the whole run).
"""

import asyncio
import logging
import time

from app.agents.searcher import search_and_summarize
from app.schemas.orchestrator import OrchestrationResult, SearcherFailure
from app.schemas.planner import ResearchPlan, SubQuestion
from app.schemas.searcher import SearcherFindings

logger = logging.getLogger(__name__)

# Cap on simultaneous Searchers per orchestration. Tune higher only if your
# Tavily / LLM rate limits allow.
MAX_CONCURRENT_SEARCHERS = 5


async def _run_one_searcher(
    sub_q: SubQuestion,
    semaphore: asyncio.Semaphore,
    max_results: int,
) -> SearcherFindings | SearcherFailure:
    """Run a single Searcher. Returns findings on success, SearcherFailure on error."""

    async with semaphore:

        # Log a human-readable line so we can SEE in the terminal which Searcher just started.
        # `!r` formats the value with repr() — adds quotes around strings.
        logger.info(f"Searcher start: {sub_q.id} — {sub_q.question!r}")

        # try/except wraps the work so ONE Searcher's crash doesn't bring down all the others.
        try:
            
            findings = await asyncio.to_thread(
                search_and_summarize,
                question=sub_q.question,
                max_results=max_results,
            )

            # Success path — return the findings object.
            return findings

        except Exception as exc:
            # `logger.exception(...)` logs the message AND the full stack trace.
            # Critical for debugging — without it, we'd just see "Searcher X failed" with no detail.
            logger.exception(f"Searcher {sub_q.id} crashed")

            return SearcherFailure(
                sub_question_id=sub_q.id,
                sub_question=sub_q.question,
                error_type=type(exc).__name__,  # e.g. "RateLimitError"
                error_message=str(exc),         # the human-readable message
            )


async def orchestrate(plan: ResearchPlan, max_results_per_search: int = 5) -> OrchestrationResult:
    """
    Dispatch one Searcher per sub-question, run them in parallel, return merged result.
    """

    # Log how many sub-questions we're about to fan out — useful for understanding what's happening at runtime.
    logger.info(
        f"Orchestrator start: {len(plan.sub_questions)} sub-questions, "
        f"max {MAX_CONCURRENT_SEARCHERS} concurrent"
    )
    
    
    start = time.perf_counter()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_SEARCHERS)
    results = await asyncio.gather(
        *[
            _run_one_searcher(sq, semaphore, max_results_per_search)
            for sq in plan.sub_questions
        ]
    )



    elapsed = time.perf_counter() - start
    
    findings: list[SearcherFindings] = [r for r in results if isinstance(r, SearcherFindings)]
    failures: list[SearcherFailure] = [r for r in results if isinstance(r, SearcherFailure)]

    # Concise summary line for terminal output (the .2f formats elapsed to 2 decimal places).
    logger.info(
        f"Orchestrator done in {elapsed:.2f}s — "
        f"{len(findings)} ok, {len(failures)} failed"
    )

    # Build and return the structured result. This is what the FastAPI endpoint serializes to JSON.
    return OrchestrationResult(
        plan=plan,
        findings=findings,
        failures=failures,
        elapsed_seconds=round(elapsed, 2),
        success_count=len(findings),
        failure_count=len(failures),
        # `min(...)` because if you only had 3 sub-questions, you only had 3 parallel —
        # not the full semaphore capacity of 5. This is just for human reporting.
        parallel_searchers=min(len(plan.sub_questions), MAX_CONCURRENT_SEARCHERS),
    )
