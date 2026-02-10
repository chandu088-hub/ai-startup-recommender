"""One-off ingestion script for loading startup ideas into Endee."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pydantic import ValidationError

from app.config import Settings, get_settings
from app.embeddings import EmbeddingService
from app.schemas import StartupIdea
from app.vector_store import VectorStoreClient, VectorStoreError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = Path("data/startup_ideas.json")


def load_ideas() -> List[StartupIdea]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing data file: {DATA_PATH}")

    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    raw_items = payload.get("ideas") if isinstance(payload, dict) else payload
    if not isinstance(raw_items, list):
        raise ValueError("The data file must contain a list of ideas or an 'ideas' array")

    ideas: List[StartupIdea] = []
    for idx, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Idea entry #{idx} must be an object")
        entry = dict(raw)
        if "idea_id" not in entry and "id" in entry:
            entry["idea_id"] = entry.pop("id")
        try:
            ideas.append(StartupIdea(**entry))
        except ValidationError as exc:  # pragma: no cover - data validation
            raise ValueError(f"Invalid idea entry at index {idx}: {exc}") from exc
    return ideas


def combine_fields(idea: StartupIdea) -> str:
    title = idea.title.strip()
    description = idea.description.strip()
    if not title or not description:
        raise ValueError("Each idea must include both 'title' and 'description'")
    return f"{title}\n{description}"


def build_vector_store(settings: Settings) -> VectorStoreClient:
    return VectorStoreClient(
        base_url=str(settings.endee_base_url),
        collection=settings.vector_collection,
        timeout_seconds=settings.request_timeout_seconds,
    )


def run_ingestion(
    *,
    vector_store: Optional[VectorStoreClient] = None,
    embedding_service: Optional[EmbeddingService] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Execute the ingestion flow and return summary statistics."""

    settings = settings or get_settings()
    vector_store = vector_store or build_vector_store(settings)
    embedding_service = embedding_service or EmbeddingService(settings.model_name)

    logger.info("Validating Endee availability at %s", settings.endee_base_url)
    vector_store.check_health()
    vector_store.ensure_index_ready()

    ideas = load_ideas()
    if not ideas:
        logger.warning("No startup ideas found at %s", DATA_PATH)
        return {"processed": 0, "unique": 0, "inserted": 0, "verification_hits": []}

    seen: set[str] = set()
    unique_ideas: List[StartupIdea] = []
    corpus: List[str] = []
    for idx, idea in enumerate(ideas, start=1):
        if idea.idea_id in seen:
            logger.debug("Skipping duplicate idea_id=%s", idea.idea_id)
            continue
        seen.add(idea.idea_id)
        unique_ideas.append(idea)
        corpus.append(combine_fields(idea))
        logger.debug("Prepared idea %s (%d/%d)", idea.idea_id, idx, len(ideas))

    if not unique_ideas:
        logger.warning("All ideas were duplicates; nothing to ingest")
        return {"processed": len(ideas), "unique": 0, "inserted": 0, "verification_hits": []}

    logger.info("Generating %d embeddings", len(unique_ideas))
    embeddings = embedding_service.embed_texts(corpus)
    if len(embeddings) != len(unique_ideas):
        raise RuntimeError("Embedding generation returned unexpected vector count")

    inserted = vector_store.upsert_ideas(unique_ideas, embeddings)
    verification_hits = verify_ingestion(vector_store, embedding_service, corpus)

    stats = {
        "processed": len(ideas),
        "unique": len(unique_ideas),
        "inserted": inserted,
        "verification_hits": verification_hits,
    }
    logger.info("Completed ingestion: %s", stats)
    return stats


def verify_ingestion(
    vector_store: VectorStoreClient,
    embedding_service: EmbeddingService,
    corpus: Sequence[str],
) -> List[str]:
    if not corpus:
        return []
    sample_text = corpus[0]
    embedding = embedding_service.generate_embedding(sample_text)
    try:
        results = vector_store.search_similar_ideas(embedding, top_k=3)
    except VectorStoreError as exc:  # pragma: no cover - diagnostic
        logger.warning("Verification search failed: %s", exc)
        return []

    hits: List[str] = []
    for idx, result in enumerate(results, start=1):
        idea_id = result.idea.idea_id
        hits.append(idea_id)
        logger.info("Verification hit #%d: %s (score=%.3f)", idx, idea_id, result.score)
    return hits


def main() -> None:
    try:
        stats = run_ingestion()
        logger.info("Ingestion finished with stats: %s", stats)
    except (VectorStoreError, FileNotFoundError, ValueError) as exc:
        logger.error("Ingestion failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
