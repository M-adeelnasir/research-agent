"""
LLM client with Groq → OpenAI/Core42 fallback.

Strategy:
- Both providers expose an OpenAI-compatible API, so we use the openai SDK for both
  (just different api_key and base_url).
- Try the primary provider first (configured in .env via PRIMARY_LLM).
- On rate-limit / quota / overload errors, automatically fall back to the other.
- Log which provider served each call so you can see fallback happening.

Public function:
    call_llm(messages, response_model=None) -> tuple[content, provider_name]
"""

import logging
from typing import Any, NamedTuple, Type, TypeVar

import instructor
from openai import APIStatusError, RateLimitError
from pydantic import BaseModel

from app.config import settings
# IMPORTANT: import langfuse_setup BEFORE importing OpenAI so env vars are set
# in time for langfuse.openai's auto-instrumentation to take effect.
from app.observability.langfuse_setup import is_langfuse_active

# Conditional import — use Langfuse-wrapped OpenAI when enabled, plain otherwise.
# Both classes have identical interfaces (langfuse.openai is a drop-in replacement).
# Using print() because Python's logging isn't configured yet at module import time.
if is_langfuse_active():
    try:
        from langfuse.openai import OpenAI  # type: ignore[assignment]
        print("[llm.client] using langfuse.openai — LLM calls will be auto-traced")
    except ImportError as exc:
        # Package not installed → fall back to plain openai
        from openai import OpenAI  # type: ignore[assignment]
        print(f"[llm.client] WARNING: langfuse not installed ({exc}) — using plain openai")
else:
    from openai import OpenAI
    print("[llm.client] Langfuse not active — using plain openai (no tracing)")

logger = logging.getLogger(__name__)

# Generic type for structured responses
T = TypeVar("T", bound=BaseModel)


class LLMResult(NamedTuple):
    """What every call_llm returns.

    Use it like:
        result = call_llm([...])
        result.content    # the actual answer (str or Pydantic instance)
        result.provider   # "groq" or "openai"
        result.model      # e.g. "llama-3.3-70b-versatile" or "gpt-4o"
    """
    content: Any
    provider: str
    model: str


# ─── Build raw OpenAI clients (one per provider) ──────────────────────────────
# We build them once at module load. Each subsequent call_llm reuses them.

_groq_raw = OpenAI(
    api_key=settings.GROQ_API_KEY,
    base_url=settings.GROQ_BASE_URL,
)

_openai_raw = OpenAI(
    api_key=settings.OPENAI_API_KEY,
    base_url=settings.OPENAI_BASE_URL,
)

# instructor-patched versions for structured (Pydantic) output
_groq_structured = instructor.from_openai(_groq_raw)
_openai_structured = instructor.from_openai(_openai_raw)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _is_quota_error(exc: Exception) -> bool:
    """True if the exception means 'try the other provider'.

    Handles three cases:
    1. Direct RateLimitError / APIStatusError (status 429 or 503)
    2. Wrapped in instructor's InstructorRetryException — walk __cause__ chain
    3. Fallback: substring match on the error message
    """
    # Case 1 — direct from openai SDK
    if isinstance(exc, RateLimitError):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in (429, 503):
        return True

    # Case 2 — walk the exception chain (instructor wraps the original via `raise ... from e`)
    cause = exc.__cause__
    while cause is not None:
        if isinstance(cause, RateLimitError):
            return True
        if isinstance(cause, APIStatusError) and cause.status_code in (429, 503):
            return True
        cause = cause.__cause__

    # Case 3 — substring fallback (defense in depth — covers any other wrapping)
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in [
            "rate_limit_exceeded",
            "rate limit reached",
            "tokens per minute",
            "error code: 429",
            "error code: 503",
        ]
    )


def _provider_config(name: str):
    """Return (raw_client, structured_client, model_name) for a provider."""
    if name == "groq":
        return _groq_raw, _groq_structured, settings.GROQ_MODEL
    elif name == "openai":
        return _openai_raw, _openai_structured, settings.OPENAI_MODEL
    raise ValueError(f"Unknown provider: {name}")


def _call_provider(
    provider: str,
    messages: list[dict],
    response_model: Type[T] | None,
    temperature: float,
) -> Any:
    """Invoke a single provider. Returns Pydantic instance or raw string."""
    raw, structured, model = _provider_config(provider)

    if response_model is not None:
        # Structured output via instructor
        return structured.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_model=response_model,
        )
    else:
        # Plain text response
        response = raw.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content


# ─── Public API ───────────────────────────────────────────────────────────────

def call_llm(
    messages: list[dict],
    response_model: Type[T] | None = None,
    *,
    temperature: float = 0.0,
) -> LLMResult:
    """
    Call the LLM with automatic provider fallback.

    Args:
        messages: list of {"role": "system|user|assistant", "content": "..."}
        response_model: optional Pydantic class. If given, returns a parsed instance.
                        If None, returns the raw string content.
        temperature: 0.0 = deterministic, 1.0 = creative. Default 0.0.

    Returns:
        LLMResult(content, provider, model)
    """
    primary = settings.PRIMARY_LLM
    fallback = "openai" if primary == "groq" else "groq"
    _, _, primary_model = _provider_config(primary)
    _, _, fallback_model = _provider_config(fallback)

    # Try primary
    try:
        logger.info(f"LLM call → primary: {primary} ({primary_model})")
        content = _call_provider(primary, messages, response_model, temperature)
        return LLMResult(content=content, provider=primary, model=primary_model)
    except Exception as exc:
        if _is_quota_error(exc):
            logger.warning(
                f"{primary} hit rate limit/quota ({type(exc).__name__}) — "
                f"falling back to {fallback} ({fallback_model})"
            )
            content = _call_provider(fallback, messages, response_model, temperature)
            return LLMResult(content=content, provider=fallback, model=fallback_model)
        # Non-quota error — re-raise (something else is wrong)
        logger.error(f"{primary} failed with non-quota error: {exc}")
        raise
