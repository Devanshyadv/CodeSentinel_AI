"""
CodeSentinel configuration module.

Loads all settings from environment variables / .env file using
pydantic-settings. Every tuneable knob lives here so callers never
import os directly.
"""

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── GitHub ────────────────────────────────────────────────────────────────
    GITHUB_TOKEN: str = Field(
        default="",
        description="Personal access token with repo + PR scopes.",
    )

    # ── OpenAI (optional fallback) ────────────────────────────────────────────
    OPENAI_API_KEY: Optional[str] = Field(
        default=None,
        description="OpenAI API key; leave empty to use Ollama exclusively.",
    )

    # ── Ollama ────────────────────────────────────────────────────────────────
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Base URL for the local Ollama server.",
    )
    LLM_MODEL: str = Field(
        default="llama3.2",
        description="Ollama model tag used for all agent LLM calls.",
    )

    # ── Embeddings ────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = Field(
        default="all-MiniLM-L6-v2",
        description="SentenceTransformers model used for FAISS embeddings.",
    )

    # ── Retrieval ─────────────────────────────────────────────────────────────
    FAISS_INDEX_PATH: Path = Field(
        default=Path("./data/faiss_index"),
        description="Directory where FAISS + BM25 indices are persisted.",
    )

    # ── Agent behaviour ───────────────────────────────────────────────────────
    CONFIDENCE_THRESHOLD: float = Field(
        default=0.70,
        description="Minimum critic overall_score for a fix to be accepted.",
    )
    MAX_RETRIES: int = Field(
        default=3,
        description="Max fix-regeneration attempts before forcing PR creation.",
    )
    MAX_FILES_TO_REVIEW: int = Field(
        default=5,
        description="Maximum number of files the planner selects for review.",
    )

    # ── Repository cloning ────────────────────────────────────────────────────
    REPO_CLONE_DIR: Path = Field(
        default=Path("./data/repos"),
        description="Local directory where repositories are cloned.",
    )

    # ── API ───────────────────────────────────────────────────────────────────
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8000)

    # ── Logging ───────────────────────────────────────────────────────────────
    LOG_LEVEL: str = Field(default="INFO")


# Module-level singleton — import `settings` everywhere instead of Settings()
settings = Settings()
