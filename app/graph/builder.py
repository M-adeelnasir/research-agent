"""
Build the LangGraph — Phase 4 Batch P (Browser Worker added).

Graph shape — the FULL Phase 4 swarm (so far):

    START → planner
              ↓
            searcher_dispatcher ←──────┐
              ↓                         │
            critic                      │
              ↓ (conditional)           │
              ├── pending → searcher_dispatcher (LOOP)
              └── done    → fact_checker
                              ↓
                           synthesizer
                              ↓
                       browser_worker          ← NEW (enriches sources)
                              ↓
                       citation_verifier
                              ↓
                             END
"""

from langgraph.graph import END, StateGraph

from app.graph.nodes import (
    browser_worker_node,
    citation_verifier_node,
    critic_node,
    fact_checker_node,
    planner_node,
    route_after_critic,
    searcher_dispatcher_node,
    synthesizer_node,
)
from app.graph.state import SessionState


def build_research_graph():
    """Create and compile the full research graph."""

    graph = StateGraph(SessionState)

    # Register all nodes
    graph.add_node("planner", planner_node)
    graph.add_node("searcher_dispatcher", searcher_dispatcher_node)
    graph.add_node("critic", critic_node)
    graph.add_node("fact_checker", fact_checker_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("browser_worker", browser_worker_node)
    graph.add_node("citation_verifier", citation_verifier_node)

    # Entry point
    graph.set_entry_point("planner")

    # Direct edges
    graph.add_edge("planner", "searcher_dispatcher")
    graph.add_edge("searcher_dispatcher", "critic")
    graph.add_edge("fact_checker", "synthesizer")
    graph.add_edge("synthesizer", "browser_worker")
    graph.add_edge("browser_worker", "citation_verifier")
    graph.add_edge("citation_verifier", END)

    # Conditional edge after critic — loop back or move on
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "searcher_dispatcher": "searcher_dispatcher",
            "fact_checker": "fact_checker",
        },
    )

    return graph.compile()


# Build once at module load — reused across all requests.
research_graph = build_research_graph()
