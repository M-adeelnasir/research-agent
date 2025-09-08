"""
LLM-as-Judge agent — Phase 4 Batch Q.

The Judge reads a research question + rubric + candidate answer, and produces
a structured score (accuracy, completeness, citation quality, per-topic verdict).

Why LLM-as-judge instead of manual grading?
- Manual grading 60 outputs takes a full afternoon. LLM judging takes 5 minutes.
- The same judge model evaluates ALL candidates → fair comparison.
- This is the industry-standard approach (Anthropic, OpenAI, every academic eval).

Bias mitigation:
- We use a strict, structured rubric (Pydantic schema).
- The same judge sees both baseline and swarm answers, so any bias affects both equally.
- Temperature is 0 — deterministic per identical input.
"""

import asyncio
import logging

from pydantic import BaseModel, Field

from app.llm.client import call_llm
from app.schemas.judge import JudgeScore, TopicCoverage

logger = logging.getLogger(__name__)


JUDGE_SYSTEM_PROMPT = """You are an impartial, strict evaluator of AI research outputs.

You receive:
- A research question
- A list of expected topics the answer should cover (the rubric)
- An optional list of specific facts the answer should include
- An AI-generated answer

Score the answer on three dimensions, each from 1 to 10:

1. accuracy_score:
   - 1 = many factual errors
   - 5 = mostly correct but mixed
   - 10 = all claims are factually correct

2. completeness_score:
   - 1 = missed almost all expected topics
   - 5 = covered about half
   - 10 = covered every expected topic thoroughly

3. citation_quality_score:
   - 1 = no citations at all
   - 5 = some citations but unevenly applied
   - 10 = every substantive claim is cited; citations point to real, relevant sources

For EACH expected topic, mark "yes" / "partial" / "no" based on coverage.

Provide 2-3 sentences of reasoning explaining the overall scores.

Be STRICT. Don't grade on a curve. A vague hand-wavy answer that misses specifics
should score lower than a focused answer that covers the topics directly.
"""


def _format_rubric(expected_topics: list[str], expected_facts: list[str]) -> str:
    """Format the rubric block for the Judge prompt."""
    topics_block = "\n".join(f"  - {t}" for t in expected_topics)
    if expected_facts:
        facts_block = "\n".join(f"  - {f}" for f in expected_facts)
        return (
            f"Expected topics:\n{topics_block}\n\n"
            f"Expected facts (must appear in answer):\n{facts_block}"
        )
    return f"Expected topics:\n{topics_block}"


def judge_answer(
    question: str,
    expected_topics: list[str],
    expected_facts: list[str],
    answer: str,
) -> JudgeScore:
    """
    Run the LLM-as-judge (sync). Wrapped via asyncio.to_thread in the runner.
    """
    logger.info(f"Judge start: {question[:60]!r}")

    user_prompt = (
        f"Research question:\n{question}\n\n"
        f"{_format_rubric(expected_topics, expected_facts)}\n\n"
        f"AI-generated answer to evaluate:\n{answer}\n\n"
        "Now produce your structured score."
    )

    result = call_llm(
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_model=JudgeScore,
        temperature=0.0,
    )

    score: JudgeScore = result.content
    # Stamp telemetry server-side (the LLM doesn't know which provider answered)
    score.llm_provider = result.provider
    score.llm_model = result.model

    logger.info(
        f"Judge done: acc={score.accuracy_score} "
        f"complete={score.completeness_score} cite={score.citation_quality_score}"
    )
    return score


async def judge_answer_async(
    question: str,
    expected_topics: list[str],
    expected_facts: list[str],
    answer: str,
) -> JudgeScore:
    """Async wrapper — runs the sync judge in a thread."""
    return await asyncio.to_thread(
        judge_answer, question, expected_topics, expected_facts, answer
    )
