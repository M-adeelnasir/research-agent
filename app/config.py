"""
Application settings — loaded from .env via pydantic-settings.

Anywhere in the app, do:
    from app.config import settings
    settings.GROQ_API_KEY  # type-safe access

Why pydantic-settings (not raw os.getenv)?
- Type validation (string vs int vs float)
- Default values
- Documented in one place
- One import everywhere — no scattered os.getenv calls
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All app configuration. Loaded from .env automatically."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- LLM provider routing ---
    PRIMARY_LLM: Literal["groq", "openai"] = "groq"

    # --- Groq ---
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # --- OpenAI / Core42 (OpenAI-compatible) ---
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4o"

    # --- Local embeddings (sentence-transformers) ---
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

    # --- Langfuse observability (Phase 5 Batch U) ---
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_HOST: str = "http://localhost:3000"
    LANGFUSE_ENABLED: bool = False

    # --- Tools ---
    TAVILY_API_KEY: str = ""
    SERPER_API_KEY: str = ""
    EXA_API_KEY: str = ""
    GITHUB_TOKEN: str = ""

    # --- App ---
    APP_ENV: Literal["development", "production"] = "development"
    LOG_LEVEL: str = "INFO"

    # --- Cost guards ---
    MAX_COST_PER_SESSION: float = 5.00
    MAX_AGENT_INVOCATIONS: int = 30
    MAX_TOOL_CALLS_PER_AGENT: int = 8


# Singleton — import this everywhere, not the class.
settings = Settings()
