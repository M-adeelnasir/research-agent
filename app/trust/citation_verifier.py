"""
Citation verifier — Phase 4 Batch O.

For each [N] citation in the FinalReport's sections:
1. Find the surrounding sentence
2. Look up source N from sources_cited[N-1]
3. Compute embedding similarity between sentence and source snippet
4. If similarity < 0.7 → flag as "weak"
5. If similarity < 0.5 → flag as "very_weak"

Catches "citation hallucination" — when the LLM cites a source that doesn't
actually back the surrounding claim.

We use sentence-transformers (local, free) instead of an embedding API.
"""

import logging
import re
from typing import TYPE_CHECKING

from app.llm.embeddings import cosine_similarity, get_embeddings

if TYPE_CHECKING:  # avoid runtime circular import
    from app.schemas.synthesizer import CitationWarning, FinalReport

logger = logging.getLogger(__name__)


# Thresholds — tuneable
WEAK_THRESHOLD = 0.7        # below this = "weak" warning
VERY_WEAK_THRESHOLD = 0.5   # below this = "very_weak" warning

# Limit how much source text to embed (full pages get expensive)
SOURCE_TEXT_TRUNCATE = 1500


# Matches any single citation like [1] or comma-separated [1, 2, 3]
_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# Sentence splitter — simple but works for English research prose
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences. Conservative — keeps citations intact."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _extract_citations_from_section(content: str) -> list[tuple[int, str]]:
    """
    Find every [N] in the section and return (citation_num, surrounding_sentence).
    Handles compound citations like [1, 2, 3] by yielding one tuple per number.
    """
    out: list[tuple[int, str]] = []
    for sentence in _split_sentences(content):
        for match in _CITATION_PATTERN.finditer(sentence):
            for num_str in match.group(1).split(","):
                try:
                    out.append((int(num_str.strip()), sentence))
                except ValueError:
                    continue
    return out


def verify_report_citations(report: "FinalReport") -> list["CitationWarning"]:
    """
    Verify every citation in the report. Returns warnings for weak ones.
    Sync — wrapped via asyncio.to_thread in the graph node.
    """
    # Late import — avoids circular dependency at module import time
    from app.schemas.synthesizer import CitationWarning

    # ── 1. Collect all (citation_num, sentence, section_heading) triples ─────
    work: list[tuple[int, str, str]] = []
    for section in report.sections:
        for num, sentence in _extract_citations_from_section(section.content):
            work.append((num, sentence, section.heading))

    if not work:
        logger.info("[citation_verifier] no citations found in report")
        return []

    # ── 2. Build deduped text list to embed ──────────────────────────────────
    # Two kinds of text get embedded:
    #   - sentences (the claims being made)
    #   - source texts (the evidence being cited)
    # Dedupe so we don't embed the same thing twice.
    text_to_index: dict[str, int] = {}
    items_to_check: list[tuple[int, str, str, int, int]] = []
    # ↑ tuple = (citation_num, sentence, section_heading, sentence_idx, source_idx)

    sources = report.sources_cited
    for num, sentence, heading in work:
        # Skip invalid citation numbers (LLM cited [99] when only 5 sources exist)
        if num < 1 or num > len(sources):
            logger.warning(
                f"[citation_verifier] citation [{num}] is out of range "
                f"(only {len(sources)} sources cited) — skipping"
            )
            continue

        source = sources[num - 1]
        source_text = (source.full_content or source.snippet or source.title)[:SOURCE_TEXT_TRUNCATE]
        if not source_text.strip():
            continue

        sentence_idx = text_to_index.setdefault(sentence, len(text_to_index))
        source_idx = text_to_index.setdefault(source_text, len(text_to_index))
        items_to_check.append((num, sentence, heading, sentence_idx, source_idx))

    if not items_to_check:
        return []

    # ── 3. Batch-embed all unique texts in one call ──────────────────────────
    unique_texts = list(text_to_index.keys())
    logger.info(
        f"[citation_verifier] embedding {len(unique_texts)} unique texts "
        f"for {len(items_to_check)} citation checks"
    )
    embeddings = get_embeddings(unique_texts)

    # ── 4. Compute similarity per citation, flag weak ones ───────────────────
    warnings: list[CitationWarning] = []
    for num, sentence, heading, sent_idx, src_idx in items_to_check:
        sim = cosine_similarity(embeddings[sent_idx], embeddings[src_idx])

        if sim >= WEAK_THRESHOLD:
            continue  # citation looks fine

        severity = "very_weak" if sim < VERY_WEAK_THRESHOLD else "weak"
        source = report.sources_cited[num - 1]

        warnings.append(CitationWarning(
            citation_number=num,
            section_heading=heading,
            surrounding_text=sentence,
            cited_source_url=str(source.url),
            cited_source_title=source.title,
            similarity_score=round(sim, 3),
            severity=severity,
        ))

    logger.info(
        f"[citation_verifier] {len(warnings)} warnings flagged "
        f"out of {len(items_to_check)} citations"
    )
    return warnings
