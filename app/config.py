"""Application-level configuration utilities."""

from functools import lru_cache
from typing import Optional

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    app_name: str = Field(
        default="AI Startup Idea Recommendation System",
        description="Human-readable application name.",
    )
    model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="SentenceTransformer model identifier used for embeddings.",
    )
    endee_base_url: AnyHttpUrl = Field(
        default="http://localhost:8080",
        description="Base URL for the Endee vector database instance.",
    )
    vector_collection: str = Field(
        default="startup-ideas",
        description="Collection name inside Endee used to store startup vectors.",
    )
    default_top_k: int = Field(
        default=5,
        ge=1,
        description="Default number of ideas returned in semantic search endpoints.",
    )
    rag_max_suggestions: int = Field(
        default=3,
        ge=1,
        description="Maximum personalized recommendations surfaced by the RAG pipeline.",
    )
    llm_endpoint: Optional[AnyHttpUrl] = Field(
        default=None,
        description="Optional HTTP endpoint for an LLM completion service.",
    )
    llm_api_key: Optional[str] = Field(
        default=None,
        description="Bearer/API key used when calling the configured LLM endpoint.",
    )
    request_timeout_seconds: int = Field(
        default=10,
        ge=1,
        description="Timeout budget for outbound HTTP requests in seconds.",
    )

    model_config = SettingsConfigDict(
        env_prefix="AI_STARTUP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached copy of the settings object."""

    return Settings()
