"""
Eval runner — Phase 4 Batch Q.

For each question in eval_set.json:
  1. Calls GET /research          (Phase 1 single-agent baseline)
  2. Calls GET /research-v3       (full Phase 4 swarm)
  3. Scores BOTH outputs via the LLM-as-judge
  4. Saves raw outputs + scores to tests/eval/results/run_<timestamp>.json

Usage:
    # Make sure uvicorn is running on http://localhost:8000 first.
    python -m tests.eval.runner                  # all 10 questions
    python -m tests.eval.runner --max 3          # just the first 3 (smoke test)
    python -m tests.eval.runner --base-url http://localhost:8001
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import httpx

from app.agents.judge import judge_answer_async

logger = logging.getLogger(__name__)

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"
RESULTS_DIR = Path(__file__).parent / "results"


# ─── HTTP timeouts ────────────────────────────────────────────────────────────
# Baseline /research is fast (one Searcher).
# Swarm /research-v3 can take 60-120s for complex queries.
BASELINE_TIMEOUT = 90.0
SWARM_TIMEOUT = 300.0


# ─── Answer formatting ────────────────────────────────────────────────────────
def format_baseline_answer(response_json: dict) -> str:
    """Convert /research response (SearcherFindings) → plain text for the judge."""
    summary = response_json.get("summary", "")
    facts = response_json.get("key_facts", [])
    sources = response_json.get("sources", [])

    facts_block = "\n".join(f"- {f}" for f in facts) if facts else "(no key facts extracted)"
    sources_block = "\n".join(
        f"[{i+1}] {s.get('title', '')} ({s.get('url', '')})"
        for i, s in enumerate(sources)
    ) if sources else "(no sources)"

    return (
        f"Summary:\n{summary}\n\n"
        f"Key facts:\n{facts_block}\n\n"
        f"Sources cited:\n{sources_block}"
    )


def format_swarm_answer(response_json: dict) -> str:
    """Convert /research-v3 response → plain text for the judge."""
    report = response_json.get("final_report")
    if not report:
        return "(no final_report in response)"

    sections = report.get("sections", [])
    sections_block = "\n\n".join(
        f"## {s.get('heading', '')}\n{s.get('content', '')}"
        for s in sections
    )

    sources = report.get("sources_cited", [])
    sources_block = "\n".join(
        f"[{i+1}] {s.get('title', '')} ({s.get('url', '')})"
        for i, s in enumerate(sources)
    ) if sources else "(no sources)"

    return (
        f"Title: {report.get('title', '')}\n\n"
        f"Executive summary:\n{report.get('executive_summary', '')}\n\n"
        f"{sections_block}\n\n"
        f"Conclusion:\n{report.get('conclusion', '')}\n\n"
        f"Sources cited:\n{sources_block}\n\n"
        f"Overall confidence: {report.get('overall_confidence', '?')}/100"
    )


# ─── HTTP calls ───────────────────────────────────────────────────────────────
async def call_baseline(client: httpx.AsyncClient, query: str) -> tuple[dict, float]:
    """Call /research. Returns (json_response, elapsed_seconds)."""
    start = time.perf_counter()
    response = await client.get(
        f"/research?query={quote_plus(query)}",
        timeout=BASELINE_TIMEOUT,
    )
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    return response.json(), elapsed


async def call_swarm(client: httpx.AsyncClient, query: str) -> tuple[dict, float]:
    """Call /research-v3. Returns (json_response, elapsed_seconds)."""
    start = time.perf_counter()
    response = await client.get(
        f"/research-v3?query={quote_plus(query)}",
        timeout=SWARM_TIMEOUT,
    )
    elapsed = time.perf_counter() - start
    response.raise_for_status()
    return response.json(), elapsed


# ─── Per-question evaluation ──────────────────────────────────────────────────
async def evaluate_one(client: httpx.AsyncClient, question_obj: dict) -> dict:
    """Run baseline + swarm + judge for one question. Returns a result dict."""
    q_id = question_obj["id"]
    q = question_obj["question"]
    topics = question_obj["expected_topics"]
    facts = question_obj.get("expected_facts", [])

    out: dict = {
        "question_id": q_id,
        "difficulty": question_obj["difficulty"],
        "question": q,
        "expected_topics": topics,
        "expected_facts": facts,
        "baseline": None,
        "swarm": None,
        "error": None,
    }

    # ── Baseline ──
    try:
        print(f"  [Q{q_id}] calling /research (baseline)...")
        baseline_json, baseline_elapsed = await call_baseline(client, q)
        baseline_answer = format_baseline_answer(baseline_json)
        print(f"  [Q{q_id}] baseline done in {baseline_elapsed:.1f}s, scoring...")
        baseline_score = await judge_answer_async(q, topics, facts, baseline_answer)
        out["baseline"] = {
            "elapsed_seconds": round(baseline_elapsed, 2),
            "answer_preview": baseline_answer[:500],
            "score": baseline_score.model_dump(),
        }
    except Exception as exc:
        logger.exception(f"baseline failed for Q{q_id}")
        out["baseline"] = {"error": f"{type(exc).__name__}: {exc}"}

    # ── Swarm ──
    try:
        print(f"  [Q{q_id}] calling /research-v3 (swarm)...")
        swarm_json, swarm_elapsed = await call_swarm(client, q)
        swarm_answer = format_swarm_answer(swarm_json)
        print(f"  [Q{q_id}] swarm done in {swarm_elapsed:.1f}s, scoring...")
        swarm_score = await judge_answer_async(q, topics, facts, swarm_answer)
        out["swarm"] = {
            "elapsed_seconds": round(swarm_elapsed, 2),
            "answer_preview": swarm_answer[:500],
            "score": swarm_score.model_dump(),
            "citation_warnings_count": len(
                swarm_json.get("final_report", {}).get("citation_warnings", [])
            ),
        }
    except Exception as exc:
        logger.exception(f"swarm failed for Q{q_id}")
        out["swarm"] = {"error": f"{type(exc).__name__}: {exc}"}

    return out


# ─── Main runner ──────────────────────────────────────────────────────────────
def load_eval_set() -> list[dict]:
    with EVAL_SET_PATH.open() as f:
        data = json.load(f)
    return data["questions"]


def save_results(results: list[dict], run_id: str) -> Path:
    """Save the results JSON. Returns the output path."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"run_{run_id}.json"
    payload = {
        "run_id": run_id,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def print_quick_summary(results: list[dict]) -> None:
    """Print a quick aggregate to stdout."""
    print("\n" + "=" * 60)
    print("EVAL RUN — QUICK SUMMARY")
    print("=" * 60)

    baseline_scores = [r["baseline"]["score"] for r in results if r.get("baseline", {}).get("score")]
    swarm_scores = [r["swarm"]["score"] for r in results if r.get("swarm", {}).get("score")]

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 2) if xs else 0.0

    if baseline_scores:
        b_acc = mean([s["accuracy_score"] for s in baseline_scores])
        b_com = mean([s["completeness_score"] for s in baseline_scores])
        b_cit = mean([s["citation_quality_score"] for s in baseline_scores])
    else:
        b_acc = b_com = b_cit = 0.0

    if swarm_scores:
        s_acc = mean([s["accuracy_score"] for s in swarm_scores])
        s_com = mean([s["completeness_score"] for s in swarm_scores])
        s_cit = mean([s["citation_quality_score"] for s in swarm_scores])
    else:
        s_acc = s_com = s_cit = 0.0

    def lift(b: float, s: float) -> str:
        if b == 0:
            return "n/a"
        return f"{((s - b) / b) * 100:+.0f}%"

    print(f"\n{'Metric':<20} {'Baseline':<10} {'Swarm':<10} {'Lift':<10}")
    print("-" * 60)
    print(f"{'Accuracy':<20} {b_acc:<10} {s_acc:<10} {lift(b_acc, s_acc):<10}")
    print(f"{'Completeness':<20} {b_com:<10} {s_com:<10} {lift(b_com, s_com):<10}")
    print(f"{'Citation quality':<20} {b_cit:<10} {s_cit:<10} {lift(b_cit, s_cit):<10}")
    print()
    print(f"Total questions evaluated: {len(results)}")
    print(f"Baseline successes:        {len(baseline_scores)}")
    print(f"Swarm successes:           {len(swarm_scores)}")
    print()


async def run_eval(max_questions: int, base_url: str) -> None:
    eval_set = load_eval_set()
    if max_questions > 0:
        eval_set = eval_set[:max_questions]

    print(f"\nStarting eval — {len(eval_set)} question(s), backend={base_url}")
    print(f"  baseline timeout: {BASELINE_TIMEOUT}s, swarm timeout: {SWARM_TIMEOUT}s\n")

    run_id = datetime.now().strftime("%Y%m%dT%H%M%S")
    results: list[dict] = []

    async with httpx.AsyncClient(base_url=base_url) as client:
        for q_obj in eval_set:
            try:
                result = await evaluate_one(client, q_obj)
                results.append(result)
            except Exception as exc:
                logger.exception(f"evaluate_one crashed for Q{q_obj.get('id')}")
                results.append({
                    "question_id": q_obj.get("id"),
                    "question": q_obj.get("question"),
                    "error": f"{type(exc).__name__}: {exc}",
                })

    out_path = save_results(results, run_id)
    print(f"\n✓ Results saved → {out_path}")
    print_quick_summary(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the eval harness.")
    parser.add_argument(
        "--max",
        type=int,
        default=0,
        help="Max number of questions to evaluate (0 = all). Use --max 3 for a smoke test.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the running FastAPI server.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        asyncio.run(run_eval(max_questions=args.max, base_url=args.base_url))
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
