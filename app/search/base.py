"""Shared vector store protocol, filter/hit models, and RRF helper."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from app.processing.chunker import Chunk


FilterValue = str | list[str] | None


def _normalize_filter_values(value: FilterValue) -> list[str]:
    """Normalize a string or list-of-strings filter value into a clean deduplicated list."""
    if value is None:
        return []
    raw_items = [value] if isinstance(value, str) else list(value)
    cleaned: list[str] = []
    for item in raw_items:
        stripped = item.strip()
        if stripped and stripped not in cleaned:
            cleaned.append(stripped)
    return cleaned


@dataclass(frozen=True, slots=True)
class MetadataFilter:
    """Exact-match metadata filters (single value or list of values) for OpenSearch and FAISS."""

    file_name: FilterValue = None
    doc_id: FilterValue = None
    mime_type: FilterValue = None
    source: FilterValue = None

    def to_dict(self) -> dict[str, list[str]]:
        """Return only populated filter fields mapped to normalized value lists."""
        mapping: dict[str, list[str]] = {}
        for field_name in ("file_name", "doc_id", "mime_type", "source"):
            values = _normalize_filter_values(getattr(self, field_name))
            if values:
                mapping[field_name] = values
        return mapping

    def is_empty(self) -> bool:
        return not self.to_dict()

    def matches(self, metadata: dict[str, Any]) -> bool:
        """Return True when a chunk metadata record satisfies all active filters."""
        for field_name, allowed_values in self.to_dict().items():
            if metadata.get(field_name) not in allowed_values:
                return False
        return True


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single ranked retrieval hit returned by hybrid search."""

    chunk_id: str
    doc_id: str
    file_name: str
    source: str
    mime_type: str
    modified_time: str
    page: int
    chunk_index: int
    chunk_text: str
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    web_view_link: str | None = None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ordered (id, score) rankings using Reciprocal Rank Fusion."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (item_id, _score) in enumerate(ranking, start=1):
            fused[item_id] += 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))


@dataclass(frozen=True, slots=True)
class BulkUpsertResult:
    """Per-document summary returned by bulk chunk upserts."""

    indexed_count: int
    failed_doc_errors: dict[str, str] = field(default_factory=dict)


@runtime_checkable
class BaseVectorStore(Protocol):
    """Protocol implemented by OpenSearch and FAISS hybrid vector stores."""

    def ensure_index(self) -> None:
        """Create or load the underlying index if needed."""
        ...

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> BulkUpsertResult:
        """Bulk-upsert chunk metadata and L2-normalized embedding vectors."""
        ...

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Remove all indexed chunks associated with doc_id."""
        ...

    def delete_stale_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Remove chunks for doc_id whose chunk_id is not in keep_chunk_ids."""
        ...

    def refresh(self) -> None:
        """Flush buffered writes so changes are immediately searchable."""
        ...

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        *,
        top_k: int = 6,
        candidate_k: int = 24,
        filters: MetadataFilter | None = None,
    ) -> list[SearchHit]:
        """Run BM25 + dense vector hybrid search fused via RRF with metadata filtering."""
        ...

    def count(self) -> int:
        """Return total number of indexed chunks."""
        ...

    def health_check(self) -> dict[str, Any]:
        """Return store readiness/health details."""
        ...
