"""Embedding utilities built on top of SentenceTransformers."""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Provides lazy-loaded embedding generation."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:  # pragma: no cover - defensive logging
                logger.exception("Failed to initialize SentenceTransformer: %s", exc)
                raise
        return self._model

    def embed_texts(self, texts: Iterable[str]) -> List[List[float]]:
        """Return embeddings for the supplied texts."""

        texts = [text for text in texts if text]
        if not texts:
            return []

        model = self._load_model()
        try:
            vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=False)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.exception("Embedding generation failed: %s", exc)
            raise RuntimeError("Failed to compute embeddings") from exc

        return [vector.tolist() if hasattr(vector, "tolist") else list(vector) for vector in vectors]

    def generate_embedding(self, text: str) -> List[float]:
        """Return a single embedding vector for the provided text."""

        if not text or not text.strip():
            raise ValueError("Text must be a non-empty string")

        vectors = self.embed_texts([text.strip()])
        if not vectors:
            raise RuntimeError("Failed to compute embedding for the supplied text")
        return vectors[0]


_GLOBAL_EMBEDDING_SERVICE = EmbeddingService()


def generate_embedding(text: str) -> List[float]:
    """Module-level helper optimized for reuse across importers."""

    return _GLOBAL_EMBEDDING_SERVICE.generate_embedding(text)
