"""
Agent Swarm — FastAPI entry point.

Run from project root:
    uvicorn app.main:app --reload

Then open in browser:
    http://localhost:8000          (root endpoint)
    http://localhost:8000/docs     (auto-generated interactive API docs)
    http://localhost:8000/test-llm (smoke-test the LLM router)
"""

import logging

from fastapi import FastAPI, HTTPException

import asyncio
import time

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.agents.critic import critic_review_async
from app.agents.orchestrator import orchestrate
from app.agents.planner import plan_research
from app.agents.searcher import search_and_summarize
from app.api.sse import format_sse_event, serialize_node_update
from app.config import settings
from app.graph.builder import research_graph
from app.llm.client import call_llm
from app.tools.tavily_tool import tavily_search

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=settings.LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ─── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Agent Swarm",
    description="Multi-agent research system — Phase 1: Walking Skeleton",
    version="0.1.0",
)

# CORS for the Next.js frontend (Phase 5 Batch S)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3001",  # Next.js dev server
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    """Root endpoint — proves the server is alive."""
    return {
        "status": "ok",
        "message": "Agent Swarm backend is running",
        "phase": "1 — walking skeleton",
        "primary_llm": settings.PRIMARY_LLM,
    }


@app.get("/health")
def health():
    """Health check endpoints."""
    return {"status": "healthy"}


@app.get("/test-llm")
def test_llm():
    """
    Smoke-test the LLM router.

    Calls the configured primary LLM (Groq) with a tiny prompt.
    If Groq is rate-limited, automatically falls back to OpenAI/Core42.
    Returns the content + which provider answered.
    """
    try:
        result = call_llm(
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Reply briefly."},
                {"role": "user", "content": "Say exactly: 'hello, agent swarm'"},
            ],
        )
        return {
            "provider_used": result.provider,
            "model_used": result.model,
            "response": result.content,
        }
    except Exception as exc:
        logger.exception("LLM test failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/plan")
def plan(query: str):
    """
    Phase 2 Batch E — run only the Planner agent (no Searchers yet).

    Try in browser:
        http://localhost:8000/plan?query=Impact+of+GLP-1+drugs+on+pharma+industry
        http://localhost:8000/plan?query=How+does+rust+borrow+checker+work
        http://localhost:8000/plan?query=Why+did+the+Roman+Empire+fall
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    try:
        plan = plan_research(query=query)
        return plan.model_dump(mode="json")
    except Exception as exc:
        logger.exception("Planner failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/test-critic")
async def test_critic(query: str):
    """
    Phase 3 Batch J — runs Planner → Searchers → Critic, returns the Critic's review.

    This is a STANDALONE test endpoint. It does NOT loop back to do more research
    even if the Critic asks for follow-ups — that wiring comes in Batch K.

    Try in browser:
        http://localhost:8000/test-critic?query=Compare+LangChain+and+LangGraph
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    try:
        plan = await asyncio.to_thread(plan_research, query=query)
        orch = await orchestrate(plan=plan)
        review = await critic_review_async(plan=plan, findings=orch.findings)

        return {
            "plan": plan.model_dump(mode="json"),
            "orchestration_summary": {
                "elapsed_seconds": orch.elapsed_seconds,
                "success_count": orch.success_count,
                "failure_count": orch.failure_count,
            },
            "critic_review": review.model_dump(mode="json"),
        }
    except Exception as exc:
        logger.exception("test-critic failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/research-v3/stream")
async def research_v3_stream(query: str):
    """
    Phase 5 Batch R — SSE-streamed version of /research-v3.

    Streams Server-Sent Events as each graph node completes, so the frontend
    can show live progress instead of a 60-120 second blank loader.

    Try with curl:
        curl -N "http://localhost:8000/research-v3/stream?query=Who+invented+Python"

    Or in a browser via EventSource:
        const es = new EventSource('/research-v3/stream?query=...');
        es.addEventListener('node_complete', (e) => console.log(JSON.parse(e.data)));
        es.addEventListener('done', () => es.close());
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    async def event_generator():
        start = time.perf_counter()
        # Accumulate the full state as nodes complete, so we can emit the final
        # report at the end without a second graph run.
        accumulated_state: dict = {"query": query}

        try:
            yield format_sse_event("start", {"query": query})

            # LangGraph's astream yields one dict per node completion.
            # Shape: {node_name: partial_state_dict}
            async for update in research_graph.astream({"query": query}):
                summary = serialize_node_update(update)
                summary["elapsed_ms"] = int((time.perf_counter() - start) * 1000)
                yield format_sse_event("node_complete", summary)

                # Merge each node's partial state into our accumulator so we
                # have the final state ready when the graph finishes.
                for _node_name, partial_state in update.items():
                    if isinstance(partial_state, dict):
                        accumulated_state.update(partial_state)

            # Emit the full final report so the frontend doesn't have to call
            # /research-v3 again (which would re-run the entire swarm).
            final_report = accumulated_state.get("final_report")
            if final_report is not None:
                try:
                    report_payload = (
                        final_report.model_dump(mode="json")
                        if hasattr(final_report, "model_dump")
                        else final_report
                    )
                    yield format_sse_event("final_report", report_payload)
                except Exception:
                    logger.exception("failed to serialize final_report for SSE")

            yield format_sse_event(
                "done",
                {"total_elapsed_ms": int((time.perf_counter() - start) * 1000)},
            )
        except Exception as exc:
            logger.exception("SSE stream failed")
            yield format_sse_event(
                "error",
                {"error": str(exc), "type": type(exc).__name__},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # tells nginx not to buffer
        },
    )


@app.get("/research-v3")
async def research_v3(query: str):
    """
    Phase 2 Batch G — same as /research-v2, but orchestrated by LangGraph.

    Behavior is identical to v2 right now. The difference: it goes through
    a graph (planner → searcher_dispatcher → END), which gives us cycles,
    checkpointing, and streaming for later phases.

    Try in browser:
        http://localhost:8000/research-v3?query=Compare+LangChain+and+LangGraph
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    try:
        # ainvoke runs the whole graph asynchronously, returns the final merged state.
        # The initial state has only `query`; nodes fill in plan, findings, etc.
        final_state = await research_graph.ainvoke({"query": query})
        return final_state
    except Exception as exc:
        logger.exception("research-v3 failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/research-v2")
async def research_v2(query: str, max_results_per_search: int = 5):
    """
    Phase 2 Batch F — full multi-agent flow:
        Planner → ResearchPlan → parallel Searchers → merged findings.

    Compare to /research (Phase 1, single Searcher) to feel the difference.

    Try in browser:
        http://localhost:8000/research-v2?query=Why+is+Python+slow+compared+to+C
        http://localhost:8000/research-v2?query=Compare+LangChain+and+LangGraph
    """
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    try:
        # Run Planner in a thread so it doesn't block the event loop
        plan = await asyncio.to_thread(plan_research, query=query)

        # Orchestrator already async — runs Searchers in parallel
        result = await orchestrate(plan=plan, max_results_per_search=max_results_per_search)

        return result.model_dump(mode="json")
    except Exception as exc:
        logger.exception("research-v2 failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/research")
def research(query: str, max_results: int = 5):
    """
    Phase 1 Searcher endpoint — runs a single research agent end-to-end.

    Try in browser:
        http://localhost:8000/research?query=Who+invented+Python
        http://localhost:8000/research?query=What+is+GLP-1&max_results=4
    """
    if not 1 <= max_results <= 10:
        raise HTTPException(status_code=400, detail="max_results must be between 1 and 10")
    if not query.strip():
        raise HTTPException(status_code=400, detail="query cannot be empty")

    try:
        findings = search_and_summarize(question=query, max_results=max_results)
        return findings.model_dump(mode="json")
    except Exception as exc:
        logger.exception("Searcher failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@app.get("/test-tavily")
def test_tavily(query: str = "What is the capital of France?", max_results: int = 3):
    """
    Smoke-test the Tavily search tool.

    Try it: http://localhost:8000/test-tavily?query=GLP-1+drugs&max_results=5
    """
    try:
        results = tavily_search(query=query, max_results=max_results)
        return {
            "query": query,
            "result_count": len(results),
            "results": [r.model_dump(mode="json") for r in results],
        }
    except Exception as exc:
        logger.exception("Tavily test failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
