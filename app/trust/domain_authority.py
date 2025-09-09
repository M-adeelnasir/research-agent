"""
Domain authority lookup — used in dimension #2 of the trust score.

Authority scores (0-100) are hardcoded by tier. This is intentional:
- No external API calls = free, fast, deterministic
- Easy to inspect ("why does this domain score X?")
- Easy to extend — just add a line to DOMAIN_AUTHORITY

Lookup order in get_domain_authority:
    1. Exact match in DOMAIN_AUTHORITY
    2. Walk parent domains (subdomain.example.com → example.com)
    3. Wildcard suffix match (anything ending in ".gov", ".edu", etc.)
    4. DEFAULT_AUTHORITY (40)
"""

from urllib.parse import urlparse


# ─── Tier 1 (90-100), Tier 2 (70-89), Tier 3 (40-69) ──────────────────────────
DOMAIN_AUTHORITY: dict[str, int] = {
    # Tier 1 — encyclopedias, top journals, governments, peer-reviewed
    "wikipedia.org":     95,
    "nature.com":        95,
    "science.org":       95,
    "ncbi.nlm.nih.gov":  92,
    "pubmed.gov":        92,
    "arxiv.org":         90,
    "ieee.org":          88,
    "acm.org":           88,

    # Tier 2 — major news, established platforms
    "reuters.com":       82,
    "apnews.com":        82,
    "nytimes.com":       80,
    "wsj.com":           80,
    "ft.com":            80,
    "bbc.co.uk":         80,
    "bbc.com":           80,
    "economist.com":     78,
    "bloomberg.com":     78,
    "github.com":        78,
    "stackoverflow.com": 75,
    "wired.com":         72,
    "techcrunch.com":    70,
    "theverge.com":      70,
    "arstechnica.com":   72,

    # Tier 3 — moderate (curated platforms, well-known blogs)
    "linkedin.com":      55,
    "dev.to":            55,
    "medium.com":        50,
    "substack.com":      50,
    "reddit.com":        50,
    "hashnode.com":      50,
    "quora.com":         45,
}

# Wildcard suffixes — applied if no exact match found
WILDCARD_AUTHORITY: list[tuple[str, int]] = [
    (".gov.uk",  90),
    (".gov",     90),
    (".edu",     88),
    (".ac.uk",   88),
    (".int",     85),
]

DEFAULT_AUTHORITY = 40


def get_domain_authority(url: str | None) -> int:
    """
    Return a 0-100 authority score for the host of `url`.

    Examples:
        "https://en.wikipedia.org/wiki/Python"  →  95
        "https://docs.python.org/3/"            →  60 (parent: python.org → fallback default)
        "https://nasa.gov/news"                 →  90 (wildcard .gov)
        "https://random-blog.example"           →  40 (default)
    """
    if not url:
        return DEFAULT_AUTHORITY

    try:
        parsed = urlparse(str(url))
        host = (parsed.hostname or "").lower()
    except Exception:
        return DEFAULT_AUTHORITY

    if not host:
        return DEFAULT_AUTHORITY

    # Strip leading "www."
    if host.startswith("www."):
        host = host[4:]

    # 1. Exact match
    if host in DOMAIN_AUTHORITY:
        return DOMAIN_AUTHORITY[host]

    # 2. Walk parent domains (api.github.com → github.com)
    parts = host.split(".")
    for i in range(1, len(parts) - 1):
        parent = ".".join(parts[i:])
        if parent in DOMAIN_AUTHORITY:
            return DOMAIN_AUTHORITY[parent]

    # 3. Wildcard suffix match
    for suffix, score in WILDCARD_AUTHORITY:
        if host.endswith(suffix):
            return score

    # 4. Default
    return DEFAULT_AUTHORITY
