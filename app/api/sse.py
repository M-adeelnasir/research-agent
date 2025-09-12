"""
SSE helpers — Phase 5 Batch R.

Converts LangGraph node updates into small, JSON-safe summaries
that can be streamed to a browser via Server-Sent Events.

Why summaries instead of full state?
- Some state values are Pydantic models, which can be serialized but get big fast.
- The frontend only needs progress signals (which agent finished + key counts).
- The final full state is still available via the existing /research-v3 endpoint.
"""

import json
from typing import Any


def format_sse_event(event: str, data: Any) -> str:
    """
    Format one SSE event for transmission.

    Wire format (per the W3C EventSource spec):
        event: <name>
        data: <json>
        <blank line>
    """
    json_data = json.dumps(data, default=str, ensure_ascii=False)
    return f"event: {event}\ndata: {json_data}\n\n"


def serialize_node_update(update: dict) -> dict:
    """
    Convert a LangGraph node update dict → a small SSE-friendly summary.

    LangGraph yields one dict per node completion. Keys are node names,
    values are the partial state that node produced. We extract the most
    useful signals per node for the frontend to render.
    """
    if not update:
        return {"node": "unknown"}

    # update has shape {node_name: partial_state_dict}
    node_name, state_partial = next(iter(update.items()))
    summary: dict[str, Any] = {"node": node_name}

    if not isinstance(state_partial, dict):
        return summary

    if node_name == "planner":
        plan = state_partial.get("plan")
        if plan is not None:
            summary["sub_questions_count"] = len(getattr(plan, "sub_questions", []))
            summary["complexity"] = getattr(plan, "estimated_complexity", None)
            summary["hypothesis"] = getattr(plan, "hypothesis", None)

    elif node_name == "searcher_dispatcher":
        findings = state_partial.get("findings", [])
        summary["findings_total"] = len(findings) if isinstance(findings, list) else 0
        summary["round_success"] = state_partial.get("success_count", 0)
        summary["round_failures"] = state_partial.get("failure_count", 0)
        summary["round_elapsed_seconds"] = state_partial.get("elapsed_seconds", 0)

    elif node_name == "critic":
        review = state_partial.get("critic_review")
        if review is not None:
            summary["overall_quality"] = getattr(review, "overall_quality", None)
            summary["gaps_count"] = len(getattr(review, "gaps_found", []))
            summary["follow_ups_count"] = len(getattr(review, "follow_up_sub_questions", []))
        summary["iterations"] = state_partial.get("critic_iterations", 0)

    elif node_name == "fact_checker":
        results = state_partial.get("fact_check_results", [])
        if isinstance(results, list):
            summary["claims_checked"] = len(results)
            summary["confirmed"] = sum(1 for r in results if getattr(r, "verdict", None) == "confirmed")
            summary["contradicted"] = sum(1 for r in results if getattr(r, "verdict", None) == "contradicted")

    elif node_name == "synthesizer":
        report = state_partial.get("final_report")
        if report is not None:
            summary["sections_count"] = len(getattr(report, "sections", []))
            summary["overall_confidence"] = getattr(report, "overall_confidence", None)
            summary["title"] = getattr(report, "title", None)

    elif node_name == "browser_worker":
        report = state_partial.get("final_report")
        if report is not None:
            sources = getattr(report, "sources_cited", [])
            enriched = sum(1 for s in sources if getattr(s, "full_content", None))
            summary["sources_total"] = len(sources)
            summary["sources_enriched"] = enriched

    elif node_name == "citation_verifier":
        report = state_partial.get("final_report")
        if report is not None:
            warnings = getattr(report, "citation_warnings", [])
            summary["warnings_count"] = len(warnings)
            summary["very_weak_count"] = sum(
                1 for w in warnings if getattr(w, "severity", None) == "very_weak"
            )

    return summary
