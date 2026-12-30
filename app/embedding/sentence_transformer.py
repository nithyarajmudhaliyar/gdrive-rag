"""Batched SentenceTransformer embedder (BAAI/bge-small-en-v1.5) with LRU query cache."""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array safely (zero vectors stay zero)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / safe_norms


class SentenceTransformerEmbedder:
    """Thread-safe BGE embedder with lazy loading and an LRU query embedding cache."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        batch_size: int = 32,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        query_cache_size: int = 512,
        model: Any | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.batch_size = batch_size
        # Only apply BGE retrieval instruction automatically for BGE models.
        self.query_instruction = query_instruction if "bge-" in model_name.lower() else ""
        self.query_cache_size = max(0, query_cache_size)

        self._model = model
        self._model_lock = threading.Lock()
        self._encode_lock = threading.Lock()

        self._cache_lock = threading.Lock()
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model %s", self._model_name)
                model = SentenceTransformer(self._model_name)
                actual_dim = model.get_sentence_embedding_dimension()
                if actual_dim is not None:
                    self._dimension = int(actual_dim)
                self._model = model
            return self._model

    def warmup(self) -> None:
        """Eagerly load the backing model weights into memory."""
        self._get_model()

    @staticmethod
    def _normalize_cache_key(query: str) -> str:
        return " ".join(query.strip().split())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode document texts in batches and return L2-normalized float32 matrix."""
        if not texts:
            return np.empty((0, self._dimension), dtype=np.float32)

        model = self._get_model()
        with self._encode_lock:
            raw = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        normalized = l2_normalize(np.asarray(raw, dtype=np.float32))
        if normalized.ndim == 1:
            normalized = normalized.reshape(1, -1)
        return normalized

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a query string using the LRU cache and return an L2-normalized vector."""
        cache_key = self._normalize_cache_key(query)
        if self.query_cache_size > 0:
            with self._cache_lock:
                cached = self._query_cache.get(cache_key)
                if cached is not None:
                    self._query_cache.move_to_end(cache_key)
                    self._hits += 1
                    return cached.copy()
                self._misses += 1

        prompt_text = f"{self.query_instruction}{cache_key}" if self.query_instruction else cache_key
        matrix = self.embed_documents([prompt_text])
        vector = matrix[0].astype(np.float32, copy=True)

        if self.query_cache_size > 0:
            with self._cache_lock:
                self._query_cache[cache_key] = vector.copy()
                self._query_cache.move_to_end(cache_key)
                while len(self._query_cache) > self.query_cache_size:
                    self._query_cache.popitem(last=False)

        return vector

    def cache_info(self) -> dict[str, int]:
        """Return LRU query cache hit/miss and occupancy statistics."""
        with self._cache_lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._query_cache),
                "max_size": self.query_cache_size,
            }

    def clear_cache(self) -> None:
        """Clear cached query embeddings."""
        with self._cache_lock:
            self._query_cache.clear()
            self._hits = 0
            self._misses = 0
