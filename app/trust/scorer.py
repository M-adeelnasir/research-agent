"""
5-dimension trust scoring formula — Phase 4 Batch N.

Total = 100, broken down as:
    1. Source Count       (max 25)   how many independent sources back the claim
    2. Source Authority   (max 25)   average domain authority of sources
    3. Source Agreement   (max 20)   from fact-check verdict
    4. Recency            (max 15)   how fresh the most recent source is
    5. Verdict residual   (max 15)   bonus/penalty from verdict

Returns a TrustScoreBreakdown — both the total AND per-dimension contributions
so the score is fully transparent ("why is this 91 vs 85?").
"""

from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel

from app.tools.base import ToolResult


# Local copy of the Verdict literal — avoids import cycle with app.schemas.fact_checker
# (which imports TrustScoreBreakdown from this file).
Verdict = Literal["confirmed", "partially_confirmed", "contradicted", "unverifiable"]


class TrustScoreBreakdown(BaseModel):
    """Per-dimension contributions to the total trust score."""

    source_count: int       # 0-25
    source_authority: int   # 0-25
    source_agreement: int   # 0-20
    recency: int            # 0-15
    verdict_residual: int   # 0-15
    total: int              # 0-100 (sum, clamped)


# ─── Dimension lookup tables ──────────────────────────────────────────────────
_AGREEMENT_BY_VERDICT: dict[str, int] = {
    "confirmed": 20,
    "partially_confirmed": 12,
    "contradicted": 0,
    "unverifiable": 5,
}

_VERDICT_RESIDUAL_BY_VERDICT: dict[str, int] = {
    "confirmed": 15,
    "partially_confirmed": 8,
    "contradicted": 0,
    "unverifiable": 5,
}


# ─── Dimension functions ──────────────────────────────────────────────────────
def _score_source_count(n: int) -> int:
    """0-25 points based on number of independent sources."""
    if n <= 0:
        return 0
    if n == 1:
        return 8
    if n == 2:
        return 16
    return 25  # 3 or more


def _score_source_authority(sources: list[ToolResult]) -> int:
    """0-25 points based on average domain authority."""
    if not sources:
        return 0
    avg = sum(s.domain_authority for s in sources) / len(sources)
    return round((avg / 100.0) * 25)


def _score_recency(sources: list[ToolResult], today: date) -> int:
    """
    0-15 points based on how recent the freshest source is.
        <1 year:  15
        <5 years: 8
        else / unknown: 3
    """
    most_recent: date | None = None
    for s in sources:
        if s.published_date is not None:
            if most_recent is None or s.published_date > most_recent:
                most_recent = s.published_date

    if most_recent is None:
        return 3  # unknown date — be conservative

    days_ago = (today - most_recent).days
    if days_ago < 365:
        return 15
    if days_ago < 365 * 5:
        return 8
    return 3


# ─── Public scoring function ──────────────────────────────────────────────────
def compute_trust_score(
    sources: list[ToolResult],
    verdict: Verdict,
    *,
    today: date | None = None,
) -> TrustScoreBreakdown:
    """
    Compute a 0-100 trust score from sources + verdict.

    Args:
        sources: combined list of supporting + contradicting evidence sources.
                 More evidence = stronger conclusion (either way); the
                 source_agreement dimension captures the conflict signal.
        verdict: from the Fact-Checker.
        today: override for unit testing (defaults to today, UTC).

    Returns:
        TrustScoreBreakdown with per-dimension contributions and clamped total.
    """
    today = today or datetime.now(timezone.utc).date()

    sc = _score_source_count(len(sources))
    sa = _score_source_authority(sources)
    sag = _AGREEMENT_BY_VERDICT[verdict]
    rec = _score_recency(sources, today)
    vr = _VERDICT_RESIDUAL_BY_VERDICT[verdict]

    total = max(0, min(100, sc + sa + sag + rec + vr))

    return TrustScoreBreakdown(
        source_count=sc,
        source_authority=sa,
        source_agreement=sag,
        recency=rec,
        verdict_residual=vr,
        total=total,
    )
