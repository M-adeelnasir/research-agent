"""
Langfuse setup — Phase 5 Batch U.

Initializes Langfuse credentials at import time, so the langfuse.openai
drop-in replacement (used in app.llm.client) auto-traces every LLM call.

Robust to failure:
- If LANGFUSE_ENABLED=false → don't initialize, plain OpenAI client used.
- If the `langfuse` package isn't installed → fall back gracefully.
- If credentials are missing → don't enable.

When this works, every LLM call shows up at $LANGFUSE_HOST/traces with
prompt, response, cost, latency, and model name.
"""

import logging
import os

from app.config import settings

logger = logging.getLogger(__name__)


def is_langfuse_active() -> bool:
    """
    True if Langfuse should be wired into the LLM client.
    Used by app.llm.client to decide which OpenAI import to use.
    """
    if not settings.LANGFUSE_ENABLED:
        return False
    if not (settings.LANGFUSE_SECRET_KEY and settings.LANGFUSE_PUBLIC_KEY):
        logger.warning("LANGFUSE_ENABLED but keys are missing — Langfuse disabled")
        return False
    return True


def configure_langfuse_env() -> bool:
    """
    Push Langfuse credentials into os.environ where the langfuse SDK reads them.
    Returns True on success.

    Called once at app startup before any LLM clients are built.
    """
    if not is_langfuse_active():
        # Use print() because Python's logging may not be configured yet at import time
        print("[langfuse_setup] disabled — LANGFUSE_ENABLED is false or keys missing")
        return False

    os.environ["LANGFUSE_SECRET_KEY"] = settings.LANGFUSE_SECRET_KEY
    os.environ["LANGFUSE_PUBLIC_KEY"] = settings.LANGFUSE_PUBLIC_KEY
    os.environ["LANGFUSE_HOST"] = settings.LANGFUSE_HOST

    print(f"[langfuse_setup] env configured → traces will go to {settings.LANGFUSE_HOST}")
    return True


# Configure on module import so the env vars are set before langfuse.openai imports.
_active = configure_langfuse_env()
