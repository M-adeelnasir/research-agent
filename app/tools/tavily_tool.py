"""
Tavily search tool.

Tavily is an LLM-friendly web search API:
- Returns clean, summarized snippets (already optimized for LLM consumption)
- Free tier: 1000 searches/month
- Sign up: https://tavily.com

Usage:
    from app.tools.tavily_tool import tavily_search
    results: list[ToolResult] = tavily_search("What is GLP-1?", max_results=5)
"""

import logging
from datetime import datetime

from tavily import TavilyClient

from app.config import settings
from app.tools.base import ToolResult
from app.trust.domain_authority import get_domain_authority

logger = logging.getLogger(__name__)


# Build the client once at module load.
_client = TavilyClient(api_key=settings.TAVILY_API_KEY) if settings.TAVILY_API_KEY else None


def tavily_search(query: str, max_results: int = 5) -> list[ToolResult]:
    """
    Run a Tavily search and return normalized ToolResult objects.

    Args:
        query: search query string.
        max_results: how many results to return (Tavily caps at ~20).

    Returns:
        list of ToolResult — same shape regardless of which tool is used.
    """
    if _client is None:
        raise RuntimeError(
            "TAVILY_API_KEY is not set in .env. "
            "Sign up at https://tavily.com and add the key, then restart the server."
        )

    logger.info(f"Tavily search: {query!r} (max_results={max_results})")
    response = _client.search(query=query, max_results=max_results)

    raw_results = response.get("results", [])
    normalized = [_normalize(r) for r in raw_results]

    logger.info(f"Tavily returned {len(normalized)} results")
    return normalized


def _normalize(raw: dict) -> ToolResult:
    """Convert one Tavily result dict into our unified ToolResult."""
    url = raw["url"]
    return ToolResult(
        url=url,
        title=raw.get("title", ""),
        snippet=raw.get("content", ""),  # Tavily calls it "content"
        full_content=None,  # we don't fetch full pages here; browser worker does
        published_date=_parse_date(raw.get("published_date")),
        domain_authority=get_domain_authority(url),  # Phase 4 Batch N
        tool_name="tavily",
    )


def _parse_date(value):
    """Tavily returns dates as strings or None — be tolerant."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    except (ValueError, AttributeError):
        return None
