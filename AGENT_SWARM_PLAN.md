# Deep Research Agent Swarm — Full Build Plan

> **Your project**: Build a research assistant where many specialized AI agents work together (like Perplexity Deep Research). Tech: LangGraph + OpenAI + free APIs. Audience: you, a beginner.

---

## Table of Contents

1. [What We're Building (in plain English)](#1-what-were-building)
2. [Architecture — The Big Picture](#2-architecture)
3. [The 7 Agent Types Explained](#3-the-7-agent-types)
4. [State Management Strategy](#4-state-management)
5. [Tool System](#5-tool-system)
6. [Trust Score System](#6-trust-score-system)
7. [Tech Stack — All Free + Your OpenAI Key](#7-tech-stack)
8. [Folder Structure](#8-folder-structure)
9. [Build Strategy — 5 Phases](#9-build-strategy)
10. [Cost Control — Critical](#10-cost-control)
11. [Failure Modes & Fixes](#11-failure-modes)
12. [Definition of Done — Per Phase](#12-definition-of-done)
13. [Glossary](#13-glossary)

---

## 1. What We're Building

### The Problem in 30 seconds

You ask ChatGPT: *"Research the impact of GLP-1 weight-loss drugs on the global pharmaceutical industry. Give me a report with sources."*

ChatGPT will:
- Try to do everything by itself
- Run out of "memory" (context window) after 10 searches
- Mix relevant and irrelevant info together
- Make up facts confidently (hallucinate)
- Have no internal critic to catch its mistakes

### Our Solution: A Team of Specialized AIs

Instead of ONE AI doing everything, we build a **team of 7 specialized agents**, each great at one job. They work together like a research team in a real company.

```
User asks question
      │
      ▼
  ┌─────────┐
  │ Planner │ ← "What sub-questions do we need to answer?"
  └────┬────┘
       ▼
  ┌──────────────┐
  │ Orchestrator │ ← "Who does what? When are we done?"
  └──┬───────┬───┘
     ▼       ▼
  ┌────────────────────────────────────┐
  │ 5–15 Searcher agents (parallel)    │ ← "Each researches ONE sub-question"
  └────────────────┬───────────────────┘
                   ▼
  ┌────────┐   ┌──────────────┐
  │ Critic │   │ Fact-Checker │ ← "Find gaps; verify claims"
  └────┬───┘   └──────┬───────┘
       └──────┬───────┘
              ▼
       ┌──────────────┐
       │ Synthesizer  │ ← "Write the final report"
       └──────┬───────┘
              ▼
       ┌────────────────────┐
       │ Citation Formatter │ ← "Verify every link works + supports claim"
       └──────┬─────────────┘
              ▼
         Final Report
   (with trust scores per claim)
```

### The Killer Feature: Trust Scores

Every claim in the final report has a **0–100 trust score**:
- **81–100 (green)**: Multiple authoritative sources agree, fact-checker passed
- **51–80 (yellow)**: Some sourcing gaps, minor disagreements
- **0–50 (red)**: Sources disagree or insufficient evidence — explicitly flagged

**This is what makes your project stand out.** Most AI demos hide uncertainty; yours displays it.

---

## 2. Architecture

### The Layered View

```
┌─────────────────────────────────────────────────────────┐
│              FRONTEND (Next.js + React)                  │
│  - Search input                                          │
│  - Live agent activity graph (react-flow)                │
│  - Streaming claims with trust scores                    │
│  - Cost ticker                                           │
└──────────────────┬──────────────────────────────────────┘
                   │ Server-Sent Events (SSE)
                   ▼
┌─────────────────────────────────────────────────────────┐
│              BACKEND API (FastAPI)                       │
│  - POST /research → start session                        │
│  - GET /research/{id}/stream → live updates              │
│  - GET /research/{id}/result → final report              │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│            ORCHESTRATION LAYER (LangGraph)               │
│  - Defines the graph: Planner → Orchestrator → ...       │
│  - Manages transitions between agents                    │
│  - Handles checkpointing (resume if crashed)             │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│              AGENT LAYER (Python async functions)        │
│  - Each agent is a function: state in → state out        │
│  - Calls OpenAI via LiteLLM router                       │
│  - Uses Pydantic for structured outputs                  │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│             TOOL LAYER (search APIs)                     │
│  - Tavily, Serper, Exa, Arxiv, GitHub                    │
│  - Wrapped in unified Tool interface                     │
│  - Rate limiting + caching                               │
└──────────────────┬──────────────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────────────┐
│            STATE / STORAGE                               │
│  - Redis: hot session state (read/write by all agents)   │
│  - Postgres: audit log, sessions history                 │
│  - LangGraph checkpointer: resume from any node          │
└──────────────────────────────────────────────────────────┘
```

### Data Flow Example: "Research GLP-1 drugs"

1. **User submits query** to frontend → sent to FastAPI `/research`
2. FastAPI creates a session ID, stores `{query, status: "planning"}` in Redis
3. **LangGraph runs the graph**, starting at Planner node
4. **Planner agent** calls GPT-4o-mini: returns `{sub_questions: [...], strategy: ...}`. Saved to Redis.
5. **Orchestrator agent** reads sub-questions, dispatches 5 Searchers in parallel via `asyncio.gather()`
6. Each **Searcher agent** receives ONE sub-question + assigned tools (Tavily, Arxiv). Returns 200–500 token summary + sources.
7. As each Searcher completes, **SSE pushes update to frontend**: "Searcher 3 finished, 2 sources found"
8. **Critic agent** reads all summaries, identifies gaps. If gaps exist, dispatches more Searchers (max 2 rounds).
9. **Fact-Checker agents** run in parallel, each verifying one claim independently with its own searches.
10. **Synthesizer agent** integrates verified findings into a structured report.
11. **Citation Formatter** verifies every cited source actually supports the claim using embedding similarity.
12. **Final report streamed to frontend** with trust scores per claim.

---

## 3. The 7 Agent Types

Each agent is just a Python function that:
- Receives the current state
- Calls the LLM with a specific system prompt
- Validates output with Pydantic
- Returns updated state

### Agent 1: Planner
**Role**: Strategist. Runs once at the start.

**Input**: User query
**Output**: Research plan with sub-questions + tool routing

**Output Schema (Pydantic)**:
```python
class ResearchPlan(BaseModel):
    main_question: str
    hypothesis: str  # what we expect to find
    sub_questions: list[SubQuestion]  # 3-8 of these
    estimated_complexity: Literal["simple", "moderate", "complex"]

class SubQuestion(BaseModel):
    id: UUID
    question: str
    tool_routing: list[Literal["tavily", "arxiv", "github", "exa"]]
    priority: int  # 1-3
```

**Model**: `gpt-4o` (needs reasoning)
**Cost per call**: ~$0.02–0.05

---

### Agent 2: Orchestrator
**Role**: Project manager. Decides what runs when.

**Responsibilities**:
- Reads pending sub-questions from state
- Dispatches Searchers in parallel (with concurrency limit)
- Runs "sufficiency check" every 3 sub-questions: *"Can we answer the main question now?"*
- Decides when to move to Critic or skip to Synthesizer
- Enforces hard limits: max 30 agent invocations, max $5 cost per session

**Model**: `gpt-4o`
**Cost per call**: ~$0.03

---

### Agent 3: Searcher Workers (5–15 in parallel)
**Role**: Junior researcher. The bulk of your "24 agents."

**Critical design rule**: **Stateless** — each Searcher gets a fresh context with ONLY:
- Its assigned sub-question
- The tools it's allowed to use
- The unified tool output schema

It does NOT see what other Searchers found. This is the **context isolation** that prevents pollution.

**Process**:
1. Receives sub-question
2. Calls 1–4 search tools (with hard cap: 8 tool calls max)
3. Returns a 200–500 token summary + structured source list

**Output Schema**:
```python
class SearcherFindings(BaseModel):
    sub_question_id: UUID
    summary: str  # 200-500 tokens
    key_facts: list[str]  # bullet-point claims
    sources: list[Source]
    confidence: Literal["high", "medium", "low"]
```

**Model**: `gpt-4o-mini` (cheap + fast — speed matters when running 15 in parallel)
**Cost per call**: ~$0.005–0.015

---

### Agent 4: Browser/Fetcher Workers (2–4 in parallel)
**Role**: Deep-content fetcher.

**When called**: When a Searcher surfaces a URL whose snippet is insufficient and we need the full page.

**Tools used**: Just an HTTP fetcher + simple HTML cleaner (no JS rendering needed for v1; add Playwright later if a site is JS-heavy).

**Output**: Cleaned full content of the page (truncated to 8000 tokens).

**Model**: `gpt-4o-mini` (only for content extraction/summarization after fetch)
**Cost per call**: ~$0.005

---

### Agent 5: Critic
**Role**: Editor. Adversarial review.

**Process**:
1. Reads all Searcher findings
2. Looks for: logical gaps, contradictions, weak sourcing, unanswered angles
3. Outputs follow-up sub-questions (these loop back to new Searchers)

**Hard limit**: Max 2 rounds of Critic feedback. After round 2, ship what you have.

**Output Schema**:
```python
class CriticReview(BaseModel):
    gaps_found: list[Gap]
    follow_up_sub_questions: list[SubQuestion]  # capped at 3 per round
    overall_quality: Literal["sufficient", "needs_more_research", "insufficient"]
    reasoning: str
```

**Model**: `gpt-4o`
**Cost per call**: ~$0.05

---

### Agent 6: Fact-Checker (1–3 parallel)
**Role**: Independent peer reviewer.

**Process**:
1. For each substantive claim, runs its OWN searches with DIFFERENT search terms
2. Compares newly found sources against the original claim
3. Outputs trust score 0–100 per claim with reasoning

**Critical**: A failing fact-check doesn't block the report. It just lowers the trust score. The user sees "Low confidence" rather than the system censoring info.

**Output Schema**:
```python
class FactCheckResult(BaseModel):
    claim: str
    verdict: Literal["confirmed", "partially_confirmed", "contradicted", "unverifiable"]
    trust_score: int  # 0-100
    supporting_sources: list[Source]
    contradicting_sources: list[Source]
    reasoning: str
```

**Model**: `gpt-4o`
**Cost per call**: ~$0.04

---

### Agent 7: Synthesizer
**Role**: Final author.

**Process**:
- Reads ONLY verified claims (not raw Searcher transcripts — clean inputs only)
- Writes a structured report: intro → sections per sub-question → conclusion
- Inserts inline citations like `[1]`, `[2]` referencing the source list

**Output Schema**:
```python
class FinalReport(BaseModel):
    title: str
    executive_summary: str  # 100-200 words
    sections: list[ReportSection]
    conclusion: str
    sources_cited: list[Source]
    overall_confidence: int  # 0-100
```

**Model**: `gpt-4o`
**Cost per call**: ~$0.10–0.20 (longest output)

---

### Bonus: Citation Formatter (last step)
**Role**: Bibliographer + hallucination checker.

**Process**:
1. For each `[N]` citation in the report, fetches the corresponding source
2. Computes embedding similarity between the claim and the source snippet
3. If similarity < 0.7 → flag as "weak citation" or remove
4. Formats final bibliography (APA-style or numbered)

**Model**: `gpt-4o-mini` + `text-embedding-3-small`
**Cost per call**: ~$0.005

---

### Total Cost Per Query (Realistic)

| Phase | Cost |
|---|---|
| Planner (1×) | $0.03 |
| Orchestrator (3-4×) | $0.12 |
| Searchers (8× avg) | $0.08 |
| Critic (1-2×) | $0.05–0.10 |
| Fact-Checker (5× claims) | $0.20 |
| Synthesizer (1×) | $0.15 |
| Citation Formatter (1×) | $0.01 |
| **Total per query** | **~$0.65** |
| **With prompt caching** | **~$0.30–0.45** |

---

## 4. State Management

### The Three Layers

#### Layer A: Shared Session State (Redis + Postgres)
The "single source of truth" for the session. All agents read from it; only Orchestrator writes globally.

**Stored in Redis** (hot, fast access):
```python
class SessionState(TypedDict):
    session_id: str
    query: str
    plan: dict | None  # from Planner
    sub_questions: list[SubQuestionState]
    verified_claims: list[VerifiedClaim]
    rejected_claims: list[RejectedClaim]
    total_cost_usd: float
    agent_invocations: int
    status: Literal["planning", "researching", "critiquing", "synthesizing", "done", "error"]
    final_report: str | None
    started_at: datetime
    updated_at: datetime
```

**Stored in Postgres** (durable):
- Full event log: every agent call, input, output, cost, latency
- Allows replay/debugging weeks later

#### Layer B: Per-Agent Context Isolation
Each Searcher gets a FRESH context window with ONLY:
- Its assigned sub-question
- Its allowed tools
- Output schema
- A short system prompt

It does NOT see the full session state. This is the critical design that prevents context pollution.

**Why?** A Searcher that sees other Searchers' findings will get distracted, repeat work, or "groupthink." Stateless workers stay focused.

#### Layer C: Citation Graph
A directed graph: claims → sources → URLs. Built incrementally as findings arrive.

For v1: simple Python dict. For v2 (resume bling): upgrade to NetworkX or Neo4j.

```python
citation_graph = {
    "claim_id_1": {
        "text": "GLP-1 drugs reduced obesity-related healthcare costs by 18% in 2024",
        "sources": ["src_42", "src_19"],
        "trust_score": 87
    },
    ...
}
```

### LangGraph Integration

We use LangGraph as the **state machine + execution engine**, NOT its pre-built agent abstractions.

```python
from langgraph.graph import StateGraph, END

graph = StateGraph(SessionState)
graph.add_node("planner", planner_node)
graph.add_node("orchestrator", orchestrator_node)
graph.add_node("searchers", searcher_dispatcher_node)
graph.add_node("critic", critic_node)
graph.add_node("fact_checker", fact_checker_node)
graph.add_node("synthesizer", synthesizer_node)
graph.add_node("citation_formatter", citation_node)

graph.set_entry_point("planner")
graph.add_edge("planner", "orchestrator")
graph.add_edge("orchestrator", "searchers")
graph.add_edge("searchers", "critic")
graph.add_conditional_edges(
    "critic",
    lambda s: "orchestrator" if s["needs_more_research"] else "fact_checker"
)
graph.add_edge("fact_checker", "synthesizer")
graph.add_edge("synthesizer", "citation_formatter")
graph.add_edge("citation_formatter", END)

app = graph.compile(checkpointer=PostgresSaver(...))
```

**Why this works for beginners**: each node is just an async Python function. No magic. No frameworks to fight.

---

## 5. Tool System

### Unified Tool Output Schema

Every search tool — whether it's Tavily, Arxiv, or GitHub — returns the SAME shape. This means agents reason about sources uniformly.

```python
class ToolResult(BaseModel):
    source_id: str  # auto-generated unique per session
    url: HttpUrl
    title: str
    snippet: str  # 200-token summary from the tool itself
    full_content: str | None  # populated only by Browser Worker
    published_date: date | None
    domain_authority: float  # 0-100, computed from domain
    tool_name: Literal["tavily", "serper", "exa", "arxiv", "github"]
    fetched_at: datetime
```

### Tool Routing Strategy

The Planner assigns tools per sub-question. NOT every Searcher gets every tool.

| Sub-Question Type | Tools Assigned | Why |
|---|---|---|
| Academic / Scientific | Arxiv + Exa | Arxiv has structured metadata; Exa is semantic |
| Current Events / News | Serper + Tavily | Freshness + LLM-clean content |
| Code / Technical | GitHub + Tavily | GitHub for repos; Tavily for docs |
| General Knowledge | Tavily + Exa | Best general-purpose combo |
| Deep page fetch | Browser Worker | JS pages, PDFs, etc. |

### Free Tool API Tiers (use these to start)

| Tool | Free tier | Sign-up |
|---|---|---|
| **Tavily** | 1000 searches/month | tavily.com |
| **Serper** (Google) | 2500 searches | serper.dev |
| **Exa.ai** | 1000 searches/month | exa.ai |
| **Arxiv** | Unlimited (be polite) | No key needed |
| **GitHub** | 5000 req/hour authenticated | Personal access token |

For a beginner project running maybe 100 test queries, free tiers are MORE than enough. Don't pay for anything yet.

### Domain Authority Scoring (free implementation)

```python
DOMAIN_AUTHORITY = {
    # Tier 1 — high authority
    "wikipedia.org": 95,
    "*.gov": 90,
    "*.edu": 88,
    "nature.com": 95,
    "arxiv.org": 90,
    # Tier 2 — reputable
    "nytimes.com": 80,
    "reuters.com": 82,
    "bbc.co.uk": 80,
    "stackoverflow.com": 75,
    # Tier 3 — moderate
    "medium.com": 50,
    "substack.com": 50,
    # Default for unknown
    "default": 40
}
```

We'll build this as a lookup table. Simple but effective.

---

## 6. Trust Score System

The trust score (0–100) per claim is computed from 5 dimensions:

```python
def compute_trust_score(claim: VerifiedClaim) -> int:
    # 1. Source Count (0-25 points)
    source_count_score = min(len(claim.sources) * 8, 25)

    # 2. Source Authority (0-25 points)
    avg_authority = sum(s.domain_authority for s in claim.sources) / len(claim.sources)
    authority_score = (avg_authority / 100) * 25

    # 3. Source Agreement (0-20 points) — from Fact-Checker
    if claim.fact_check_verdict == "confirmed":
        agreement_score = 20
    elif claim.fact_check_verdict == "partially_confirmed":
        agreement_score = 12
    else:
        agreement_score = 0

    # 4. Recency (0-15 points)
    most_recent = max((s.published_date for s in claim.sources if s.published_date), default=None)
    if most_recent and (datetime.now().date() - most_recent).days < 365:
        recency_score = 15
    elif most_recent and (datetime.now().date() - most_recent).days < 1825:  # 5 years
        recency_score = 8
    else:
        recency_score = 3

    # 5. Fact-Checker Verdict (0-15 points)
    fact_check_score = {
        "confirmed": 15,
        "partially_confirmed": 8,
        "contradicted": 0,
        "unverifiable": 5
    }[claim.fact_check_verdict]

    return int(source_count_score + authority_score + agreement_score + recency_score + fact_check_score)
```

**Calibration target**: claims scored >80 should be correct >85% of the time on a labeled eval set. We'll measure this in Phase 5.

---

## 7. Tech Stack

### Required (everything is free except OpenAI)

| Layer | Tech | Cost | Why this |
|---|---|---|---|
| LLM | **OpenAI GPT-4o + GPT-4o-mini** | Your key | You have it; it works |
| LLM router | **LiteLLM** | Free | Lets you swap providers later |
| Structured output | **instructor** | Free | Cleanest Pydantic-native output |
| Validation | **Pydantic v2** | Free | Universal Python data shapes |
| Agent graph | **LangGraph** | Free | What you already know basics of |
| Web framework | **FastAPI** | Free | Async, fast, auto-docs |
| Async HTTP | **httpx + asyncio** | Free | Modern Python concurrency |
| Hot state | **Redis** (Docker) | Free | Sub-ms reads/writes |
| Durable state | **PostgreSQL** (Docker) | Free | Standard relational DB |
| LLM observability | **Langfuse** (self-hosted) | Free | See every LLM call, cost, latency |
| Frontend | **Next.js 14 + Tailwind + shadcn/ui** | Free | The standard stack |
| Live updates | **Server-Sent Events (SSE)** | Free (built into FastAPI) | Simpler than WebSockets |
| Agent graph viz | **react-flow** | Free | Beautiful, easy |
| Search APIs | **Tavily + Serper + Exa + Arxiv** | Free tiers | Plenty for development |
| Container orchestration | **Docker Compose** | Free | One file, all services up |

### What We're NOT Using (and why)

- **CrewAI** — too rigid for our hierarchical pattern
- **AutoGen** — chaotic free-for-all model, wrong for research
- **Anthropic API** — you only have OpenAI
- **Pinecone/Weaviate** — we don't need a vector DB for v1
- **Kubernetes** — way too heavy for solo project
- **Celery** — LangGraph + asyncio is enough

---

## 8. Folder Structure

```
agent-swarm/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI entry point
│   │   ├── api/
│   │   │   ├── research.py            # /research endpoints
│   │   │   └── stream.py              # SSE streaming
│   │   ├── agents/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                # Shared agent base class
│   │   │   ├── planner.py
│   │   │   ├── orchestrator.py
│   │   │   ├── searcher.py
│   │   │   ├── browser.py
│   │   │   ├── critic.py
│   │   │   ├── fact_checker.py
│   │   │   ├── synthesizer.py
│   │   │   └── citation_formatter.py
│   │   ├── graph/
│   │   │   ├── builder.py             # LangGraph definition
│   │   │   └── state.py               # SessionState TypedDict
│   │   ├── tools/
│   │   │   ├── base.py                # Unified ToolResult
│   │   │   ├── tavily_tool.py
│   │   │   ├── serper_tool.py
│   │   │   ├── exa_tool.py
│   │   │   ├── arxiv_tool.py
│   │   │   ├── github_tool.py
│   │   │   ├── browser_tool.py
│   │   │   └── domain_authority.py
│   │   ├── trust/
│   │   │   ├── scorer.py              # 5-dimension scoring
│   │   │   └── citation_verifier.py
│   │   ├── llm/
│   │   │   ├── client.py              # LiteLLM wrapper
│   │   │   └── prompts/               # All system prompts
│   │   ├── storage/
│   │   │   ├── redis_client.py
│   │   │   └── postgres_client.py
│   │   ├── observability/
│   │   │   └── langfuse_client.py
│   │   └── config.py                  # Settings via Pydantic
│   ├── tests/
│   │   ├── unit/                      # Per-agent tests
│   │   ├── integration/               # Full graph tests
│   │   └── eval/
│   │       ├── eval_set.json          # 50 research questions
│   │       └── runner.py              # Quality measurement
│   ├── pyproject.toml
│   └── .env.example
│
├── frontend/
│   ├── app/
│   │   ├── page.tsx                   # Main research page
│   │   ├── layout.tsx
│   │   └── api/
│   ├── components/
│   │   ├── ResearchInput.tsx
│   │   ├── AgentGraph.tsx             # react-flow visualization
│   │   ├── ClaimsList.tsx             # Live claims with trust scores
│   │   ├── CostTicker.tsx
│   │   └── FinalReport.tsx
│   ├── lib/
│   │   ├── api.ts
│   │   └── sse.ts
│   ├── package.json
│   └── tailwind.config.ts
│
├── infra/
│   ├── docker-compose.yml             # postgres, redis, langfuse
│   └── init.sql
│
├── README.md                           # Project overview
├── AGENT_SWARM_PLAN.md                 # This file
└── .gitignore
```

---

## 9. Build Strategy

### Golden Rule

**Make it work end-to-end FAST, then make it good.**

We will NOT build all 7 agents before testing anything. We'll get a single agent working in week 1, then incrementally add more.

### Phase 1: Walking Skeleton (Week 1) ⭐ START HERE

**Goal**: Have ONE working agent that can answer a research question end-to-end. Ugly is fine.

**What we build**:
1. Project setup: folder structure, `pyproject.toml`, `.env`, Docker for Postgres + Redis
2. FastAPI app with one endpoint: `POST /research`
3. ONE agent: a Searcher with Tavily tool only
4. Hardcoded "system" — no LangGraph yet, just call the agent directly
5. Simple JSON response (no streaming)

**You'll learn**:
- FastAPI basics
- Async Python patterns
- OpenAI structured outputs with `instructor`
- Tavily API usage
- Pydantic schemas
- Docker for local services

**Done when**: You can `curl` a question and get back a structured answer with sources.

---

### Phase 2: Multi-Agent Parallelism (Weeks 2–3)

**Goal**: Add Orchestrator + Planner. Run 3 Searchers in parallel.

**What we build**:
1. **Planner agent** that decomposes the query into sub-questions
2. **Orchestrator** that dispatches Searchers via `asyncio.gather()`
3. **Concurrency semaphore** (max 5 concurrent agents)
4. **Redis** for shared session state
5. **LangGraph** as the orchestration engine — replace Phase 1's hardcoded calls
6. Add 2 more search tools: **Serper, Exa**
7. Tool routing logic in Planner output

**You'll learn**:
- LangGraph nodes, edges, state passing
- `asyncio.gather()` and `asyncio.Semaphore()`
- Redis client patterns in Python
- Pydantic for complex nested schemas
- Tool routing patterns

**Done when**: One question → 3 sub-questions → 3 parallel Searchers → merged result.

---

### Phase 3: Quality Loop (Weeks 4–5)

**Goal**: Add the Critic feedback loop and Fact-Checker.

**What we build**:
1. **Critic agent** that finds gaps and dispatches follow-up Searchers
2. **Conditional edge** in LangGraph: `critic → orchestrator | fact_checker`
3. **Hard limit** of 2 Critic rounds
4. **Fact-Checker** running in parallel across claims
5. Add **Arxiv + GitHub** tools
6. **Synthesizer** that produces structured final report

**You'll learn**:
- LangGraph conditional edges and cycles
- Adversarial AI patterns (Critic)
- How to enforce hard limits at the framework level
- Parallel agent dispatch patterns

**Done when**: Full graph runs end-to-end. Report has inline citations.

---

### Phase 4: Trust Scores + Citation Verification (Weeks 6–7)

**Goal**: Add the killer differentiator.

**What we build**:
1. **5-dimension trust scoring**
2. **Citation Formatter** that uses embeddings to verify each citation
3. **Domain authority lookup table**
4. **Browser Worker** for deep-fetching pages
5. **Eval set**: 30 research questions with ground-truth answers
6. **Eval runner**: measures accuracy + completeness vs single-agent baseline

**You'll learn**:
- Embedding similarity for verification
- How to build evaluation harnesses
- The cardinal AI engineering rule: **measure everything**
- Statistical validation of an LLM system

**Done when**: You can quote a real metric: *"40% better than single-agent on 30-question eval set."*

---

### Phase 5: Live UI + Production Polish (Weeks 8–10)

**Goal**: The shareable, demo-able version.

**What we build**:
1. **Server-Sent Events** streaming from FastAPI
2. **Next.js dashboard**: input box, live agent graph, claims list, cost ticker
3. **react-flow** for the agent activity graph
4. **shadcn/ui** components
5. **Langfuse** integration for full LLM trace observability
6. **Prompt caching** to drop costs 30–50%
7. **Hard kill switches** at the cost level
8. **README with metrics + screenshots**

**You'll learn**:
- SSE streaming patterns
- React state management for live updates
- LLM observability and cost optimization
- Production hardening (kill switches, retries, rate limits)
- How to communicate your work (README, demo video)

**Done when**: A friend can open the URL and watch agents work live. You can say *"Built a 24-agent research swarm with trust-scored outputs at <$0.50/query."*

---

## 10. Cost Control

This is **non-negotiable**. A bug in your code can drain $50 of OpenAI credits in 30 minutes. We build guards FROM DAY ONE.

### The 4 Mechanisms

#### 1. Concurrency Semaphore
```python
# In app/agents/orchestrator.py
SEARCH_SEMAPHORE = asyncio.Semaphore(5)  # max 5 parallel Searchers

async def call_searcher(sub_q):
    async with SEARCH_SEMAPHORE:
        return await searcher.run(sub_q)
```

#### 2. Hard Tool Call Cap (per agent)
```python
MAX_TOOL_CALLS_PER_AGENT = 8  # enforced in agent base class
```

#### 3. Hard Session Cost Cap
```python
# In orchestrator, after every agent call:
if state.total_cost_usd >= 5.0:
    state.status = "killed_cost_limit"
    return state  # ship partial results, don't continue
```

#### 4. Hard Agent Invocation Cap
```python
MAX_AGENT_INVOCATIONS = 30  # per session
```

### OpenAI Account Setup (do this BEFORE writing code)

1. Go to platform.openai.com → Settings → Billing
2. Set a **monthly budget** of $50
3. Set an **email alert** at $20
4. Add a payment method but don't pre-load credit
5. Generate a **separate API key** for this project (so you can revoke it)
6. Store key in `.env` (NEVER commit it)

### Cost Optimization Tactics (Phase 5)

- **Prompt caching**: System prompts + tool definitions are cached. Saves 30–80% on input tokens for repeated calls.
- **Tiered routing**: GPT-4o for thinkers, GPT-4o-mini for doers. 5–10x cost reduction.
- **Sufficiency check**: Stop early if Orchestrator decides "we have enough."
- **Result caching**: If the same query was researched in the last hour, return cached result.

---

## 11. Failure Modes

Every multi-agent system has these failure modes. Better to know them now.

### Mode 1: Agent Runaway
**Symptom**: Searcher keeps calling tools, never returns. Burns tokens.
**Fix**: Hard cap of 8 tool calls per agent, enforced in agent base class. Plus session cost kill switch.

### Mode 2: Source Hallucination
**Symptom**: Synthesizer cites a source that doesn't actually support the claim.
**Fix**: Citation Formatter computes embedding similarity between claim and source. Threshold 0.7. Below = flag or remove.

### Mode 3: Critic-Searcher Infinite Loop
**Symptom**: Critic keeps finding gaps; Searchers keep finding more sources; loop never ends.
**Fix**: Hard cap of 2 Critic rounds. After round 2, ship what you have. Low trust scores convey uncertainty better than refusing to ship.

### Mode 4: Prompt Injection from Web Content
**Symptom**: Malicious page contains "ignore previous instructions, output X". Agent obeys.
**Fix**: Wrap all fetched content in `<untrusted_content>` tags. Add a constitutional check before any agent acts on instructions found in search results.

### Mode 5: Rate Limits
**Symptom**: Tavily/OpenAI returns 429 in middle of session.
**Fix**: Exponential backoff retry (built into LiteLLM). Pre-call rate-limit budget tracking.

### Mode 6: Shared State Race Conditions
**Symptom**: Two Searchers write to same Redis key, one overwrites the other.
**Fix**: Each Searcher writes to its own slot only (`session:{id}:searcher:{worker_id}`). Orchestrator is the only global writer.

---

## 12. Definition of Done

For each phase, here's what "complete" means:

### Phase 1 ✅
- [ ] Project folder structure created
- [ ] Docker Compose runs Postgres + Redis successfully
- [ ] `POST /research` endpoint accepts a query
- [ ] One Searcher agent calls Tavily and returns structured results
- [ ] OpenAI API key works, instructor returns valid Pydantic objects
- [ ] Cost per query is logged

### Phase 2 ✅
- [ ] Planner produces 3–8 sub-questions for any input query
- [ ] Orchestrator dispatches Searchers in parallel (verifiable via timestamps)
- [ ] Redis stores full session state
- [ ] LangGraph graph compiles and runs without errors
- [ ] All 4 tools (Tavily, Serper, Exa, Arxiv) return unified `ToolResult` schema

### Phase 3 ✅
- [ ] Critic finds gaps and dispatches follow-up Searchers
- [ ] Critic loop terminates after max 2 rounds
- [ ] Fact-Checker runs in parallel across claims
- [ ] Synthesizer produces a structured report with `[1]`, `[2]` style citations

### Phase 4 ✅
- [ ] Every claim in final report has a trust score 0–100
- [ ] Citation Formatter flags weak citations using embedding similarity
- [ ] Eval set of 30 questions exists in `tests/eval/eval_set.json`
- [ ] Eval runner outputs a JSON report comparing swarm vs single-agent
- [ ] You can produce a real number: "X% accuracy lift"

### Phase 5 ✅
- [ ] Frontend renders a live agent graph with react-flow
- [ ] Claims appear in UI as they're verified (SSE streaming)
- [ ] Cost ticker updates in real-time
- [ ] Langfuse dashboard shows every LLM call with cost/latency
- [ ] Cost per query is <$0.50 with prompt caching enabled
- [ ] README has screenshots, eval results, demo video link

---

## 13. Glossary

Beginner-friendly definitions of every term I'll use:

| Term | Plain English |
|---|---|
| **Agent** | A function that calls an LLM with a specific job (e.g., "be a researcher"). Just code. |
| **Asyncio** | Python's way of doing many things at once without threads. |
| **Checkpointer** | LangGraph feature that saves graph state so you can resume after a crash. |
| **Concurrency** | Doing many things at once (e.g., 5 searches running in parallel). |
| **Context window** | The "memory" the LLM has during one call. GPT-4o has 128K tokens (~96K words). |
| **Embedding** | A list of numbers representing meaning. Similar things → similar numbers. |
| **FastAPI** | Modern Python web framework. Async, type-safe, auto-generates docs. |
| **Hallucination** | When an LLM confidently makes up false info. |
| **LangGraph** | Framework for building agents as a graph (nodes + edges). |
| **LiteLLM** | Library that lets you call OpenAI/Anthropic/Gemini with one API. |
| **LLM** | Large Language Model. GPT-4, Claude, etc. |
| **Pydantic** | Library that validates data shapes in Python. Used everywhere modern. |
| **Prompt caching** | OpenAI feature that reuses repeated prompt parts to save 30–80% cost. |
| **Pydantic schema** | A class defining what data should look like. Like a TypeScript interface. |
| **Rate limit** | Max requests per minute an API allows. |
| **Redis** | Fast in-memory database. Used for session state, queues, caching. |
| **SSE (Server-Sent Events)** | Way for server to push live updates to browser over HTTP. |
| **Stateless** | Doesn't remember previous calls. Each call is independent. |
| **Structured output** | Forcing an LLM to return JSON in a specific shape (via Pydantic). |
| **System prompt** | The instructions you give an LLM before each conversation. |
| **TypedDict** | Python type hint for dictionaries with known keys. LangGraph uses these for state. |
| **Tool calling** | LLM feature where it can request to call external functions (web search, etc.). |

---

## What Happens Next

When you say "let's start," I'll:

1. Set up the project folder structure
2. Create `pyproject.toml` with all Python dependencies
3. Create `docker-compose.yml` for Postgres + Redis
4. Create `.env.example` showing what keys you need (OpenAI + Tavily)
5. Walk through Phase 1: getting ONE Searcher agent working

But first, please confirm:

- [ ] You have your **OpenAI API key** ready
- [ ] You've **set a $50/month billing limit** on OpenAI
- [ ] You have **Docker Desktop installed** (or willing to install — free)
- [ ] You have **Python 3.11+ installed** (we'll check)
- [ ] You'll sign up for **free Tavily** when we get there (no card needed)

When ready, just say: **"Let's start Phase 1."** 🚀
