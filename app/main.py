"""FastAPI application exposing ingestion and recommendation endpoints."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.rag_pipeline import generate_structured_startup
from app.schemas import IdeaSearchResult
from app.vector_store import VectorStoreClient, VectorStoreError
from ingest_data import run_ingestion

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()
embedding_service = EmbeddingService(settings.model_name)
vector_store = VectorStoreClient(
    base_url=str(settings.endee_base_url),
    collection=settings.vector_collection,
    timeout_seconds=settings.request_timeout_seconds,
)

try:
    vector_store.check_health()
    vector_store.ensure_index_ready()
except VectorStoreError as exc:  # pragma: no cover - startup diagnostics
    logger.warning("Vector store not ready at startup: %s", exc)

TOP_K = 5

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    profile: str = Field(..., min_length=5, description="Combined user background and interests")


class RecommendResponse(BaseModel):
    structured_startup: Dict[str, str]
    retrieved_context: List[IdeaSearchResult]


@app.get("/health")
async def health() -> Dict[str, str]:
    """Lightweight readiness probe."""

    return {"status": "ok"}


@app.post("/ingest")
async def ingest_startup_ideas() -> Dict[str, Any]:
    """Trigger the startup idea ingestion workflow."""

    try:
        stats = await run_in_threadpool(
            lambda: run_ingestion(
                vector_store=vector_store,
                embedding_service=embedding_service,
                settings=settings,
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - unexpected failure
        logger.exception("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to ingest startup ideas") from exc

    return {"stats": stats}


@app.post("/recommend", response_model=RecommendResponse)
async def recommend(payload: RecommendRequest) -> RecommendResponse:
    """Return a structured recommendation derived from semantic retrieval + RAG."""

    try:
        embedding = await run_in_threadpool(embedding_service.generate_embedding, payload.profile)
        results = await run_in_threadpool(vector_store.search_similar_ideas, embedding, TOP_K)
        structured = await run_in_threadpool(generate_structured_startup, payload.profile, results)
    except VectorStoreError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - unexpected failure
        logger.exception("Recommendation generation failed: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to generate recommendation") from exc

    return RecommendResponse(structured_startup=structured, retrieved_context=results)
