"""
Unified tool output schema.

Every search tool (Tavily, Serper, Exa, Arxiv, GitHub, ...) returns
the SAME shape: ToolResult. This means:
- Agents reason about sources uniformly, regardless of which tool found them.
- Adding a new search provider is a matter of writing one normalizer.
- Trust scoring (Phase 4) works on a single schema.
"""

from datetime import date, datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl

ToolName = Literal["tavily", "serper", "exa", "arxiv", "github", "browser"]


class ToolResult(BaseModel):
    """One search result from any tool, normalized."""

    source_id: str = Field(default_factory=lambda: f"src_{uuid4().hex[:8]}")
    url: HttpUrl
    title: str
    snippet: str  # short summary (~200 tokens) from the tool itself
    full_content: str | None = None  # populated only when Browser Worker fetches the page
    published_date: date | None = None
    domain_authority: float = 50.0  # placeholder; real scoring added in Phase 4
    tool_name: ToolName
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
