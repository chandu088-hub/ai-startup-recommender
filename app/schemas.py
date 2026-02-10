"""Pydantic models shared across the application."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class StartupIdea(BaseModel):
    """Domain representation for a startup idea."""

    idea_id: str = Field(default_factory=lambda: str(uuid4()))
    title: str = Field(..., min_length=2, max_length=200)
    description: str = Field(..., min_length=10)
    tags: List[str] = Field(default_factory=list)
    stage: Optional[str] = None
    market: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IdeaIngestRequest(BaseModel):
    """Payload accepted by the ingestion endpoint."""

    idea: StartupIdea


class BulkIdeaIngestRequest(BaseModel):
    """Payload accepted when batch ingesting startup ideas."""

    ideas: List[StartupIdea] = Field(..., min_items=1)


class SearchRequest(BaseModel):
    """Semantic search request body."""

    query: str = Field(..., min_length=3)
    top_k: Optional[int] = Field(default=None, ge=1, le=25)


class IdeaSearchResult(BaseModel):
    """Semantic search result returned to clients."""

    idea: StartupIdea
    score: float


class SearchResponse(BaseModel):
    """Response contract for semantic search."""

    results: List[IdeaSearchResult]


class RecommendationRequest(BaseModel):
    """Input body accepted by the recommendation endpoint."""

    user_background: str = Field(..., min_length=5)
    problem_statement: str = Field(..., min_length=5)
    preferences: List[str] = Field(default_factory=list)
    constraints: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=10)


class Recommendation(BaseModel):
    """Single recommendation enriched with rationale and scoring."""

    idea: StartupIdea
    rationale: str
    suitability_score: float = Field(ge=0.0, le=1.0)


class RecommendationResponse(BaseModel):
    """Response contract returned by the RAG pipeline."""

    recommendations: List[Recommendation]
    retrieved_context: List[IdeaSearchResult]
    generator_summary: str
    structured_startup: Dict[str, str] | None = None
