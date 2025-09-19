# Project Workflow — Visual Guide

> Complete data flow through the multi-agent research swarm, end to end.
> Every arrow labeled, every box explained.

---

## Master flowchart (Mermaid — renders on GitHub)

```mermaid
flowchart TD
    User([👤 User]) -->|"A: GET /research-v3?query=...
    e.g. 'Compare LangChain and LangGraph'"| API[FastAPI Endpoint]

    API -->|"B: { query }"| Planner[🗺️ Planner]

    Planner -->|"C: ResearchPlan
    main_question + hypothesis +
    1-8 sub_questions + tool_routing"| SD[🎯 Searcher Dispatcher]

    SD -->|"D: spawn N searchers
    asyncio.gather + Semaphore(5)"| S1[🔍 Searcher 1]
    SD --> S2[🔍 Searcher 2]
    SD --> S3[🔍 Searcher 3]
    SD --> SN[🔍 Searcher N]

    S1 -->|"E: Tavily search + LLM"| Findings1[SearcherFindings<br/>summary + facts + sources]
    S2 --> Findings2[SearcherFindings]
    S3 --> Findings3[SearcherFindings]
    SN --> FindingsN[SearcherFindings]

    Findings1 --> Critic{🔬 Critic<br/>review findings}
    Findings2 --> Critic
    Findings3 --> Critic
    FindingsN --> Critic

    Critic -->|"F: pending_sub_questions non-empty
    AND iterations < 2 →
    LOOP BACK"| SD

    Critic -->|"G: sufficient OR max rounds →
    move forward"| FCD[✅ Fact-Checker Dispatcher]

    FCD -->|"H: top 5 claims, parallel"| FC1[🕵️ Fact-Checker 1]
    FCD --> FC2[🕵️ Fact-Checker 2]
    FCD --> FC3[🕵️ Fact-Checker 3]
    FCD --> FC5[🕵️ Fact-Checker N]

    FC1 -->|"I: fresh Tavily search +
    5-dim trust score"| FCResult[FactCheckResults<br/>verdict + trust_score 0-100<br/>+ score_breakdown]
    FC2 --> FCResult
    FC3 --> FCResult
    FC5 --> FCResult

    FCResult -->|"J: findings + fact-checks"| Synth[📝 Synthesizer]

    Synth -->|"K: FinalReport
    title + sections with [N] citations
    + sources_cited"| BW[🌐 Browser Worker]

    BW -->|"L: parallel httpx + trafilatura
    populates full_content per source"| CV[📎 Citation Verifier]

    CV -->|"M: embed each [N] citation,
    cosine similarity vs source.
    flag if < 0.7"| FinalState[📄 FinalReport with<br/>citation_warnings]

    FinalState -->|"N: JSON response"| User

    classDef agent fill:#e7f0ff,stroke:#3b82f6,stroke-width:2px
    classDef parallel fill:#fff7e6,stroke:#f59e0b,stroke-width:2px
    classDef decision fill:#fee2e2,stroke:#ef4444,stroke-width:2px
    classDef terminal fill:#dcfce7,stroke:#16a34a,stroke-width:2px
    classDef data fill:#f5f3ff,stroke:#7c3aed

    class Planner,Synth,BW,CV agent
    class S1,S2,S3,SN,FC1,FC2,FC3,FC5 parallel
    class Critic decision
    class FinalState terminal
    class Findings1,Findings2,Findings3,FindingsN,FCResult data
```

---

## ASCII version (works everywhere)

```
                            ┌──────────┐
                            │   USER   │
                            └────┬─────┘
                                 │  A. GET /research-v3?query=...
                                 ↓
                         ┌───────────────┐
                         │   FastAPI     │
                         │  /research-v3 │
                         └───────┬───────┘
                                 │  B. { query }
                                 ↓
                         ┌───────────────┐
                         │   PLANNER     │ ◀── decomposes query
                         └───────┬───────┘
                                 │  C. ResearchPlan
                                 │     (hypothesis + 1-8 sub_questions)
                                 ↓
                  ┌─────────────────────────┐
                  │  SEARCHER DISPATCHER    │ ◀── manages parallelism
                  └────────┬────────────────┘     (asyncio.gather + Sem(5))
                           │  D. fan out
            ┌──────────┬───┴────┬──────────┬──────────┐
            ↓          ↓        ↓          ↓          ↓
        ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
        │SEARCH 1│ │SEARCH 2│ │SEARCH 3│ │  ...   │ │SEARCH N│   parallel
        └───┬────┘ └────┬───┘ └────┬───┘ └────┬───┘ └────┬───┘
            │           │          │          │          │
            └───────────┴──────────┴──────────┴──────────┘
                              │  E. SearcherFindings × N
                              │     (summary, facts, sources, confidence)
                              ↓
                       ┌──────────────┐
                       │   CRITIC     │ ◀── adversarial review
                       └──────┬───────┘
                              │
                ┌─────────────┴──────────────┐
                │                            │
       F. needs_more_research               G. sufficient
          AND iterations < 2                   OR max rounds hit
                │                            │
                ↓                            ↓
       (loop back to dispatcher       ┌──────────────┐
        with new follow-up SQs)       │ FACT-CHECKER │
                ▲                     │  DISPATCHER  │
                │                     └──────┬───────┘
                │ LOOP                       │  H. parallel, top 5 claims
                │                ┌───────────┼───────────┐
                │                ↓           ↓           ↓
                │            ┌──────┐    ┌──────┐    ┌──────┐
                │            │ FC 1 │    │ FC 2 │    │ FC N │   parallel
                │            └───┬──┘    └───┬──┘    └───┬──┘
                │                │           │           │
                │                └───────────┴───────────┘
                │                            │
                │                            │  I. FactCheckResults
                │                            │     (verdict + trust_score 0-100
                │                            │      + 5-dim score_breakdown)
                │                            ↓
                │                    ┌───────────────┐
                │                    │  SYNTHESIZER  │ ◀── writes final report
                │                    └───────┬───────┘
                │                            │  K. FinalReport
                │                            │     (title + sections with [N]
                │                            │      citations + sources_cited)
                │                            ↓
                │                    ┌───────────────┐
                │                    │BROWSER WORKER │ ◀── deep-fetch URLs
                │                    └───────┬───────┘     (httpx + trafilatura)
                │                            │  L. enriched sources_cited
                │                            │     (full_content populated)
                │                            ↓
                │                    ┌───────────────┐
                │                    │   CITATION    │ ◀── embed + compare
                │                    │   VERIFIER    │     (sentence-transformers
                │                    └───────┬───────┘      cosine similarity)
                │                            │  M. citation_warnings
                │                            │     (flagged citations < 0.7)
                │                            ↓
                │                    ┌───────────────┐
                │                    │ FINAL REPORT  │ ◀── terminal state
                │                    │   + WARNINGS  │
                │                    └───────┬───────┘
                │                            │
                │                            │  N. JSON response
                │                            ↓
                │                    ┌───────────────┐
                └────────────────────│     USER      │
                                     └───────────────┘
```

---

## Step-by-step legend

| Letter | Step | What happens | File / function |
|---|---|---|---|
| **A** | User sends query | `GET /research-v3?query=...` from browser, curl, or future UI | `app/main.py` `research_v3()` |
| **B** | API → Graph | FastAPI calls `research_graph.ainvoke({"query": query})` | `app/main.py` |
| **C** | Planner output | LLM decomposes into 1-8 sub-questions with tool routing | `app/agents/planner.py` `plan_research()` |
| **D** | Fan-out | Spawn one Searcher coroutine per sub-question | `app/agents/orchestrator.py` `orchestrate()` |
| **E** | Searcher works | Each Searcher: Tavily search → format sources → LLM summarize → SearcherFindings | `app/agents/searcher.py` `search_and_summarize()` |
| **F** | Critic LOOP | If gaps found AND iterations<2 → pending_sub_questions = critic.follow_ups → back to dispatcher | `app/graph/nodes.py` `critic_node` + `route_after_critic` |
| **G** | Critic EXIT | Sufficient OR max rounds → continue to Fact-Checker | same |
| **H** | Fact-Check fan-out | Take top 5 unique claims from findings, run independent verifications in parallel | `app/agents/fact_checker.py` `fact_check_all_claims()` |
| **I** | Trust score | For each claim: fresh Tavily search → LLM verdict → 5-dim trust_score | `app/agents/fact_checker.py` + `app/trust/scorer.py` |
| **J** | Hand-off to Synthesizer | All findings + fact-checks bundled into context | `app/graph/nodes.py` `synthesizer_node` |
| **K** | Final report | LLM writes title + executive summary + sections with [N] citations + bibliography | `app/agents/synthesizer.py` `synthesize_report()` |
| **L** | Page enrichment | Fetch each cited URL → trafilatura extracts clean text → populates `full_content` | `app/tools/browser_tool.py` `enrich_sources_with_full_content()` |
| **M** | Citation check | Embed every [N] sentence + cited source → cosine similarity → flag < 0.7 | `app/trust/citation_verifier.py` `verify_report_citations()` |
| **N** | Response | Full SessionState (plan, findings, fact-checks, final_report, warnings) returned as JSON | `app/main.py` |

---

## Data flow — what travels between agents

Each agent has clear input/output contracts (Pydantic-validated):

```
Planner:           query (str)
                   → ResearchPlan
                       ├─ main_question (str)
                       ├─ hypothesis (str)
                       ├─ sub_questions: list[SubQuestion]
                       └─ estimated_complexity

Searcher (×N):     SubQuestion
                   → SearcherFindings
                       ├─ question (str)
                       ├─ summary (str)            ← 150-400 words
                       ├─ key_facts: list[str]     ← 0-8 facts
                       ├─ sources: list[ToolResult]
                       └─ confidence: high/medium/low

Critic:            (ResearchPlan, list[SearcherFindings])
                   → CriticReview
                       ├─ gaps_found: list[Gap]
                       ├─ follow_up_sub_questions: list[SubQuestion]  ← 0-3, triggers loop
                       ├─ overall_quality: sufficient/needs_more_research/insufficient
                       └─ reasoning (str)

Fact-Checker:      claim (str)
(×5 in parallel)   → FactCheckResult
                       ├─ verdict: confirmed/partial/contradicted/unverifiable
                       ├─ trust_score: int 0-100
                       ├─ score_breakdown: TrustScoreBreakdown   ← 5 dimensions
                       ├─ supporting_sources: list[ToolResult]
                       ├─ contradicting_sources: list[ToolResult]
                       └─ reasoning (str)

Synthesizer:       (main_question, findings, fact_checks)
                   → FinalReport
                       ├─ title (str)
                       ├─ executive_summary (str)
                       ├─ sections: list[ReportSection]   ← with [N] citations
                       ├─ conclusion (str)
                       ├─ sources_cited: list[ToolResult] ← numbered bibliography
                       ├─ overall_confidence: int 0-100
                       └─ citation_warnings: []           ← populated later

Browser Worker:    FinalReport
                   → FinalReport (with sources_cited[i].full_content populated)

Citation Verifier: FinalReport
                   → FinalReport (with citation_warnings filled in)
                                                     ├─ citation_number
                                                     ├─ section_heading
                                                     ├─ surrounding_text
                                                     ├─ cited_source_url
                                                     ├─ similarity_score
                                                     └─ severity: weak/very_weak
```

---

## The cycle — Critic loop in detail

This is the only non-linear part of the graph. Worth understanding deeply.

```
Round 1 (initial):
─────────────────
  planner sets:
      pending_sub_questions = plan.sub_questions   ← e.g. [SQ1, SQ2, SQ3, SQ4]
      critic_iterations = 0
      findings = []

  searcher_dispatcher:
      runs SQ1..SQ4 in parallel
      appends 4 findings → state.findings = [F1, F2, F3, F4]

  critic reviews 4 findings:
      ├─ verdict = "needs_more_research"
      ├─ produces follow-ups: [SQ5, SQ6]
      └─ returns: pending = [SQ5, SQ6], iterations = 1
  route_after_critic → searcher_dispatcher (LOOP)


Round 2 (follow-up):
────────────────────
  searcher_dispatcher:
      runs SQ5, SQ6 in parallel
      APPENDS 2 findings → state.findings = [F1..F6]

  critic reviews 6 findings:
      ├─ verdict = "sufficient"   ← Critic is happy
      └─ returns: pending = [], iterations stays at 1
  route_after_critic → fact_checker (EXIT)


Round 3 (NEVER happens — hard cap):
───────────────────────────────────
  Even if critic asks for more, iterations >= MAX_CRITIC_ROUNDS (=2)
  forces termination. pending = [], routes to fact_checker.
```

**Key invariants:**
- `pending_sub_questions` ALWAYS holds the next round's work (or [] = done)
- `findings` ALWAYS accumulates (round-1 facts + round-2 facts + ...)
- `critic_iterations` ONLY increments when the loop fires
- Hard cap at `MAX_CRITIC_ROUNDS = 2` prevents runaway

---

## Per-query agent count

For a typical "moderate complexity" query that triggers ONE Critic loop:

| Phase | Agent invocations |
|---|---|
| Planner | 1 |
| Searchers — round 1 | 4 (parallel) |
| Critic — round 1 | 1 |
| Searchers — round 2 (follow-ups) | 2 (parallel) |
| Critic — round 2 | 1 |
| Fact-Checkers | 5 (parallel) |
| Synthesizer | 1 |
| Browser Worker | not an LLM call (just HTTP) |
| Citation Verifier | not an LLM call (just embeddings) |
| **Total LLM calls** | **15** |

Plus search calls:
- Tavily: 6 (Searchers) + 5 (Fact-Checkers) = **11 search API calls**
- HTTP fetches: ~15-20 (Browser Worker)

---

## Color key for the flowchart

| Color | Meaning |
|---|---|
| 🟦 Blue (`#e7f0ff`) | Single-instance agent (Planner, Synthesizer, Browser, Citation Verifier) |
| 🟡 Yellow (`#fff7e6`) | Parallel workers (Searchers, Fact-Checkers) |
| 🟥 Red (`#fee2e2`) | Decision point (Critic — branches to loop or exit) |
| 🟪 Purple (`#f5f3ff`) | Data being passed between stages |
| 🟢 Green (`#dcfce7`) | Terminal output (final report) |

---

## How to read the diagram

1. **Start at "USER" (top)** — that's a `GET /research-v3?query=...` request
2. **Follow letters A → N** in order — each letter is a step
3. **Critic is a diamond** because it's a conditional branch:
   - If gaps + iterations<2 → LOOP back to Searcher Dispatcher
   - Else → move forward to Fact-Checker
4. **Parallel agents** (Searchers, Fact-Checkers) all run simultaneously via `asyncio.gather`
5. **Browser Worker + Citation Verifier** are post-synthesis enrichment — they don't change the report's *content*, they enrich the sources and flag bad citations

---

## TL;DR — one paragraph

A user query enters the Planner, which decomposes it into 1–8 specialized sub-questions. The Orchestrator dispatches one Searcher per sub-question in parallel; each Searcher does an independent Tavily search and LLM summarization. The Critic then adversarially reviews all findings; if gaps exist (and we're under 2 loops), it sends new sub-questions back to the dispatcher. When the Critic is satisfied, parallel Fact-Checkers do independent verification of the top 5 claims, producing 5-dimension trust scores. The Synthesizer writes a polished final report with `[N]` inline citations. The Browser Worker deep-fetches the cited URLs for richer content. The Citation Verifier embeds each citation and its source, flagging citations whose similarity falls below 0.7. The full SessionState — plan, findings, fact-checks, final report, warnings — returns to the user as JSON.
