"""Protocol defining text embedding providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class BaseEmbedder(Protocol):
    """Interface for batched document embeddings and cached query embeddings."""

    @property
    def model_name(self) -> str:
        """Identifier of the backing embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Vector dimensionality produced by the model."""
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dimension)."""
        ...

    def embed_query(self, query: str) -> np.ndarray:
        """Return a single L2-normalized float32 embedding of shape (dimension,)."""
        ...

    def cache_info(self) -> dict[str, int]:
        """Return query embedding cache statistics."""
        ...
