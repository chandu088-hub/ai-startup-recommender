"""Utilities for interacting with the Endee vector database."""

from __future__ import annotations

import json
import logging
import math
import time
import zlib
from typing import Any, Dict, Iterable, List, Optional, Sequence

import msgpack
import requests

from app.schemas import IdeaSearchResult, StartupIdea

DEFAULT_DIMENSION = 384
DEFAULT_SPACE_TYPE = "cosine"
DEFAULT_PRECISION = "float16"
MAX_INSERT_BATCH = 64
MAX_SEARCH_EF = 512

logger = logging.getLogger(__name__)


class EndeeError(RuntimeError):
    """Raised when Endee operations fail."""


class VectorStoreError(EndeeError):
    """Raised for recoverable vector store operations."""


class VectorStoreClient:
    """Encapsulates Endee operations with resiliency helpers."""

    def __init__(
        self,
        *,
        base_url: str,
        collection: str,
        timeout_seconds: int,
        dimension: int = DEFAULT_DIMENSION,
        space_type: str = DEFAULT_SPACE_TYPE,
        precision: str = DEFAULT_PRECISION,
        max_batch_size: int = MAX_INSERT_BATCH,
        max_retries: int = 2,
    ) -> None:
        self.collection = collection
        self.timeout_seconds = timeout_seconds
        self.dimension = dimension
        self.space_type = space_type
        self.precision = precision
        self.max_batch_size = max(1, max_batch_size)
        self.max_retries = max(0, max_retries)
        self.api_root = self._normalize_base_url(base_url)
        self._index_ready = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def check_health(self) -> Dict[str, Any]:
        """Ping the Endee health endpoint."""

        response = self._request("GET", "/health", expected_status=(200,))
        return response.json()

    def ensure_index_ready(self) -> Dict[str, Any]:
        """Ensure the target collection exists and has the expected schema."""

        if self._index_ready:
            return {}

        info = self._get_index_info()
        if info is None:
            logger.info("Index '%s' missing, creating", self.collection)
            self._create_index()
            info = self._get_index_info()
            if info is None:
                raise VectorStoreError(f"Failed to verify index '{self.collection}' after creation")

        if info.get("dimension") != self.dimension:
            raise VectorStoreError(
                "Index '%s' dimension mismatch (expected %s, got %s)" % (
                    self.collection,
                    self.dimension,
                    info.get("dimension"),
                )
            )
        if info.get("space_type", "").lower() != self.space_type.lower():
            raise VectorStoreError(
                "Index '%s' space type mismatch (expected %s, got %s)" % (
                    self.collection,
                    self.space_type,
                    info.get("space_type"),
                )
            )

        self._index_ready = True
        return info

    def upsert_ideas(self, ideas: List[StartupIdea], embeddings: List[List[float]]) -> int:
        """Insert or update vectors for the supplied ideas."""

        if len(ideas) != len(embeddings):
            raise ValueError("Ideas and embeddings must be the same length")

        self.ensure_index_ready()

        payload_rows: List[List[Any]] = []
        for idea, vector in zip(ideas, embeddings):
            normalized, norm = self._normalize_vector(vector)
            metadata_blob = self._encode_metadata(idea.model_dump(mode="json"))
            payload_rows.append([
                str(idea.idea_id),
                metadata_blob,
                "{}",
                norm,
                normalized,
            ])

        total = 0
        for batch in self._chunks(payload_rows, self.max_batch_size):
            self._insert_batch(batch)
            total += len(batch)

        logger.info("Upserted %d ideas into Endee index '%s'", total, self.collection)
        return total

    def search_similar_ideas(self, embedding: List[float], top_k: int) -> List[IdeaSearchResult]:
        """Perform a similarity search and convert results to domain models."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        self.ensure_index_ready()
        vector, _ = self._normalize_vector(embedding)
        payload = {
            "k": top_k,
            "vector": vector,
            "ef": min(max(64, top_k * 8), MAX_SEARCH_EF),
            "include_vectors": False,
        }
        response = self._request(
            "POST",
            f"/index/{self.collection}/search",
            json=payload,
            headers={"Content-Type": "application/json"},
            expected_status=(200,),
        )
        return self._decode_search_results(response.content)

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    def _normalize_base_url(self, base_url: str) -> str:
        stripped = base_url.rstrip("/")
        if stripped.endswith("/api/v1"):
            return stripped
        return f"{stripped}/api/v1"

    def _request(
        self,
        method: str,
        path: str,
        *,
        expected_status: Sequence[int],
        retries: Optional[int] = None,
        **kwargs: Any,
    ) -> requests.Response:
        url = f"{self.api_root}{path}"
        attempts = (self.max_retries if retries is None else max(0, retries)) + 1
        last_error: Optional[Exception] = None

        for attempt in range(1, attempts + 1):
            try:
                response = requests.request(method, url, timeout=self.timeout_seconds, **kwargs)
            except requests.RequestException as exc:
                last_error = exc
            else:
                if response.status_code in expected_status:
                    return response
                detail = self._extract_error(response)
                last_error = VectorStoreError(
                    f"{method} {url} failed with status {response.status_code}: {detail}"
                )
            if attempt < attempts:
                sleep_for = 0.2 * attempt
                logger.warning("Retrying Endee request %s %s in %.1fs", method, url, sleep_for)
                time.sleep(sleep_for)

        raise VectorStoreError(f"Endee request {method} {url} failed: {last_error}") from last_error

    def _extract_error(self, response: requests.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text
        return payload.get("error") or payload.get("message") or response.text

    def _get_index_info(self) -> Optional[Dict[str, Any]]:
        response = self._request(
            "GET",
            f"/index/{self.collection}/info",
            expected_status=(200, 404),
        )
        if response.status_code == 404:
            return None
        return response.json()

    def _create_index(self) -> None:
        payload = {
            "index_name": self.collection,
            "dim": self.dimension,
            "space_type": self.space_type,
            "precision": self.precision,
            "M": 16,
            "ef_con": 128,
            "checksum": -1,
        }
        response = self._request(
            "POST",
            "/index/create",
            json=payload,
            expected_status=(200, 409),
        )
        if response.status_code == 409:
            logger.info("Index '%s' already existed", self.collection)

    def _insert_batch(self, rows: List[List[Any]]) -> None:
        body = msgpack.packb(rows, use_bin_type=True)
        self._request(
            "POST",
            f"/index/{self.collection}/vector/insert",
            data=body,
            headers={"Content-Type": "application/msgpack"},
            expected_status=(200,),
        )

    def _normalize_vector(self, vector: Iterable[float]) -> tuple[List[float], float]:
        values = [float(x) for x in vector]
        if len(values) != self.dimension:
            raise VectorStoreError(
                f"Vector dimension mismatch: expected {self.dimension}, got {len(values)}"
            )
        if self.space_type.lower() != "cosine":
            return values, 1.0
        norm = math.sqrt(sum(val * val for val in values)) or 1.0
        normalized = [val / norm for val in values]
        return normalized, norm

    def _encode_metadata(self, metadata: Dict[str, Any]) -> bytes:
        if not metadata:
            return b""
        json_blob = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return zlib.compress(json_blob)

    def _decode_metadata(self, blob: Any) -> Dict[str, Any]:
        if not blob:
            return {}
        data = bytes(blob)
        try:
            json_bytes = zlib.decompress(data)
            return json.loads(json_bytes.decode("utf-8"))
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Failed to decode metadata payload: %s", exc)
            return {}

    def _decode_search_results(self, payload: bytes) -> List[IdeaSearchResult]:
        try:
            decoded = msgpack.unpackb(payload, raw=False)
        except (msgpack.ExtraData, msgpack.FormatError, msgpack.StackError, ValueError) as exc:  # pragma: no cover - diagnostic
            logger.error("Failed to decode search response: %s", exc)
            return []

        if not isinstance(decoded, list):
            return []

        results: List[IdeaSearchResult] = []
        for entry in decoded:
            if not isinstance(entry, list) or len(entry) < 5:
                continue
            similarity, idea_id, meta_blob = entry[0], entry[1], entry[2]
            metadata = self._decode_metadata(meta_blob)
            if not metadata:
                continue
            metadata.setdefault("idea_id", idea_id)
            try:
                idea = StartupIdea(**metadata)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed to hydrate StartupIdea from metadata: %s", exc)
                continue
            results.append(IdeaSearchResult(idea=idea, score=float(similarity)))
        return results

    def _chunks(self, rows: List[List[Any]], size: int) -> Iterable[List[List[Any]]]:
        for idx in range(0, len(rows), size):
            yield rows[idx : idx + size]
