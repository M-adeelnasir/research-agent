"""
Browser Worker — Phase 4 Batch P.

Fetches the full main content of a URL and extracts clean text via trafilatura.
Used to enrich ToolResult.full_content so downstream agents (especially the
Citation Verifier) can work with real page text instead of short Tavily snippets.

KEY PRINCIPLE — graceful degradation:
    Browser Worker NEVER blocks the report. If a fetch fails for any reason
    (network, timeout, paywall, bot block, malformed HTML, ...), we silently
    keep the original snippet. Worst case: same quality as before this batch.
"""

import asyncio
import logging

import httpx
import trafilatura

from app.tools.base import ToolResult

logger = logging.getLogger(__name__)


# ─── Tuning knobs ─────────────────────────────────────────────────────────────
MAX_CONCURRENT_FETCHES = 5      # max parallel HTTP gets
FETCH_TIMEOUT_SECONDS = 10.0    # per-request timeout
MAX_CONTENT_CHARS = 5000        # truncate extracted content to this size


# Pretend to be a normal browser so most sites don't 403 us.
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


# ─── Single-URL fetch ─────────────────────────────────────────────────────────
async def fetch_full_content(
    url: str,
    *,
    timeout: float = FETCH_TIMEOUT_SECONDS,
    client: httpx.AsyncClient | None = None,
) -> str | None:
    """
    Fetch a URL and extract its main content as clean text.
    Returns None on ANY failure — caller treats that as "no enrichment, use snippet".

    The optional `client` lets the caller share a connection-pooled httpx client
    across many fetches (much faster than a new client per URL).
    """
    try:
        if client is None:
            # Standalone fetch — open and close our own client
            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers=_DEFAULT_HEADERS,
            ) as one_shot:
                response = await one_shot.get(url)
        else:
            response = await client.get(url)

        if response.status_code != 200:
            logger.info(f"browser: {url} → HTTP {response.status_code}, skip")
            return None

        html = response.text
        if not html:
            return None

        # trafilatura.extract returns clean main-content text, or None if it
        # can't find anything meaningful. We disable links/tables/comments to
        # keep the output focused on prose (which is what embeddings care about).
        cleaned = trafilatura.extract(
            html,
            include_links=False,
            include_tables=False,
            include_comments=False,
            no_fallback=False,  # try the slower fallback path if first pass fails
        )
        if not cleaned:
            logger.info(f"browser: {url} → trafilatura found no main content, skip")
            return None

        return cleaned[:MAX_CONTENT_CHARS]

    except httpx.TimeoutException:
        logger.info(f"browser: {url} → timeout after {timeout}s, skip")
        return None
    except httpx.HTTPError as exc:
        logger.info(f"browser: {url} → HTTP error: {exc}, skip")
        return None
    except Exception as exc:
        # Catch-all so a single bad URL never crashes the worker.
        logger.warning(
            f"browser: {url} → unexpected error {type(exc).__name__}: {exc}, skip"
        )
        return None


# ─── Parallel enrichment of many sources ──────────────────────────────────────
async def enrich_sources_with_full_content(
    sources: list[ToolResult],
    *,
    max_concurrent: int = MAX_CONCURRENT_FETCHES,
) -> list[ToolResult]:
    """
    For each source that doesn't already have full_content, fetch + extract it.

    Returns a NEW list of ToolResults (Pydantic objects are immutable in spirit —
    we use model_copy to produce updated versions, then weave them into the
    original order so the [N] numbering stays stable).

    Sources whose fetch fails are returned unchanged — they keep their snippet.
    """
    if not sources:
        return []

    # Only fetch sources that don't already have full_content
    to_fetch = [s for s in sources if not s.full_content]
    if not to_fetch:
        return list(sources)

    logger.info(
        f"Browser Worker: fetching {len(to_fetch)} of {len(sources)} sources "
        f"(max {max_concurrent} concurrent)"
    )

    semaphore = asyncio.Semaphore(max_concurrent)

    # ONE shared async client → connection pooling, way faster than per-URL clients
    async with httpx.AsyncClient(
        timeout=FETCH_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers=_DEFAULT_HEADERS,
    ) as client:

        async def fetch_one(source: ToolResult) -> ToolResult:
            async with semaphore:
                content = await fetch_full_content(str(source.url), client=client)
                if content:
                    # Pydantic's model_copy with update produces a NEW ToolResult
                    # with full_content set. Original is unchanged (immutability).
                    return source.model_copy(update={"full_content": content})
                return source  # fetch failed → return original with snippet only

        enriched = await asyncio.gather(*[fetch_one(s) for s in to_fetch])

    # Build a map: source_id → enriched ToolResult
    by_id = {s.source_id: s for s in enriched}

    # Walk the original sources list, substituting enriched versions where we have one.
    # This preserves the ORDER (and therefore the [N] numbering in citations).
    result = [by_id.get(s.source_id, s) for s in sources]

    # Stats for logging
    succeeded = sum(1 for s in result if s.full_content)
    logger.info(
        f"Browser Worker: {succeeded}/{len(sources)} sources now have full_content"
    )
    return result
