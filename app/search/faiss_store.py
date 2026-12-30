"""Persistent local FAISS + BM25 hybrid fallback store with metadata filtering."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.embedding.sentence_transformer import l2_normalize
from app.processing.chunker import Chunk
from app.search.base import (
    BulkUpsertResult,
    MetadataFilter,
    SearchHit,
    reciprocal_rank_fusion,
)

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class FaissVectorStore:
    """Thread-safe persistent FAISS IndexFlatIP + BM25Okapi hybrid store with RRF."""

    def __init__(
        self,
        *,
        index_dir: Path | str = "storage/faiss",
        dimension: int = 384,
        rrf_k: int = 60,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "index.faiss"
        self.metadata_path = self.index_dir / "metadata.json"
        self.dimension = dimension
        self.rrf_k = rrf_k

        self._lock = threading.RLock()
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        self._records: list[dict[str, Any]] = []
        self._id_to_pos: dict[str, int] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_dirty: bool = True

        self.ensure_index()

    def ensure_index(self) -> None:
        """Load persisted index.faiss and metadata.json, or initialize an empty store."""
        with self._lock:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            if self.index_path.is_file() and self.metadata_path.is_file():
                try:
                    loaded_index = faiss.read_index(str(self.index_path))
                    loaded_records = json.loads(self.metadata_path.read_text(encoding="utf-8"))
                    if (
                        loaded_index.d == self.dimension
                        and isinstance(loaded_records, list)
                        and loaded_index.ntotal == len(loaded_records)
                    ):
                        self._index = loaded_index
                        self._records = loaded_records
                        self._rebuild_id_map()
                        self._bm25_dirty = True
                        logger.info(
                            "Loaded FAISS store from %s (%d chunks)",
                            self.index_dir,
                            len(self._records),
                        )
                        return
                    logger.warning(
                        "FAISS index/metadata mismatch in %s (d=%d vs %d, ntotal=%d vs %d); reinitializing",
                        self.index_dir,
                        loaded_index.d,
                        self.dimension,
                        loaded_index.ntotal,
                        len(loaded_records) if isinstance(loaded_records, list) else -1,
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to load persisted FAISS store from %s (%s); reinitializing",
                        self.index_dir,
                        exc,
                    )

            self._index = faiss.IndexFlatIP(self.dimension)
            self._records = []
            self._id_to_pos = {}
            self._bm25 = None
            self._bm25_dirty = True

    def _rebuild_id_map(self) -> None:
        self._id_to_pos = {
            rec["chunk_id"]: idx for idx, rec in enumerate(self._records)
        }

    def _persist_locked(self) -> None:
        """Atomically persist index.faiss and metadata.json to disk."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        tmp_index = self.index_dir / "index.faiss.tmp"
        tmp_meta = self.index_dir / "metadata.json.tmp"
        faiss.write_index(self._index, str(tmp_index))
        tmp_meta.write_text(
            json.dumps(self._records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_index, self.index_path)
        os.replace(tmp_meta, self.metadata_path)

    def _rebuild_with_positions_locked(self, keep_positions: list[int]) -> None:
        new_index = faiss.IndexFlatIP(self.dimension)
        new_records: list[dict[str, Any]] = []
        if keep_positions:
            vectors = np.vstack(
                [self._index.reconstruct(pos) for pos in keep_positions]
            ).astype(np.float32, copy=False)
            new_index.add(np.ascontiguousarray(vectors))
            new_records = [self._records[pos] for pos in keep_positions]
        self._index = new_index
        self._records = new_records
        self._rebuild_id_map()
        self._bm25_dirty = True

    def _ensure_bm25_locked(self) -> BM25Okapi | None:
        if not self._records:
            self._bm25 = None
            self._bm25_dirty = False
            return None
        if self._bm25_dirty or self._bm25 is None:
            tokenized_corpus = [
                _tokenize(f"{rec.get('file_name', '')} {rec.get('chunk_text', '')}")
                for rec in self._records
            ]
            # BM25Okapi handles empty token lists safely when at least one doc has tokens.
            if any(tokenized_corpus):
                self._bm25 = BM25Okapi(tokenized_corpus)
            else:
                self._bm25 = None
            self._bm25_dirty = False
        return self._bm25

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> BulkUpsertResult:
        """Idempotently upsert chunks and L2-normalized vectors and persist to disk."""
        if not chunks:
            return BulkUpsertResult(indexed_count=0)
        matrix = l2_normalize(np.asarray(embeddings, dtype=np.float32))
        if matrix.ndim != 2 or matrix.shape != (len(chunks), self.dimension):
            raise ValueError(
                f"Expected embeddings shape ({len(chunks)}, {self.dimension}), got {matrix.shape}"
            )
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)

        with self._lock:
            incoming_ids = {chunk.chunk_id for chunk in chunks}
            if any(cid in self._id_to_pos for cid in incoming_ids):
                keep_positions = [
                    idx
                    for idx, rec in enumerate(self._records)
                    if rec["chunk_id"] not in incoming_ids
                ]
                self._rebuild_with_positions_locked(keep_positions)

            # Deduplicate within the incoming batch itself (last occurrence wins).
            dedup_map: dict[str, tuple[Chunk, np.ndarray]] = {}
            for chunk, vec in zip(chunks, matrix):
                dedup_map[chunk.chunk_id] = (chunk, vec)
            final_chunks = [pair[0] for pair in dedup_map.values()]
            final_vecs = np.ascontiguousarray(
                np.vstack([pair[1] for pair in dedup_map.values()]),
                dtype=np.float32,
            )

            base_pos = len(self._records)
            self._index.add(final_vecs)
            for offset, chunk in enumerate(final_chunks):
                self._records.append(chunk.to_metadata())
                self._id_to_pos[chunk.chunk_id] = base_pos + offset

            self._bm25_dirty = True
            self._persist_locked()
            return BulkUpsertResult(indexed_count=len(final_chunks))

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all chunks for doc_id, rebuild the FAISS index, and persist."""
        with self._lock:
            keep_positions = [
                idx
                for idx, rec in enumerate(self._records)
                if rec.get("doc_id") != doc_id
            ]
            deleted = len(self._records) - len(keep_positions)
            if deleted > 0:
                self._rebuild_with_positions_locked(keep_positions)
                self._persist_locked()
            return deleted

    def delete_stale_chunks(self, doc_id: str, keep_chunk_ids: Sequence[str]) -> int:
        """Delete chunks for doc_id whose chunk_id is not in keep_chunk_ids."""
        keep_set = set(keep_chunk_ids)
        if not keep_set:
            return self.delete_by_doc_id(doc_id)
        with self._lock:
            keep_positions = [
                idx
                for idx, rec in enumerate(self._records)
                if rec.get("doc_id") != doc_id or rec.get("chunk_id") in keep_set
            ]
            deleted = len(self._records) - len(keep_positions)
            if deleted > 0:
                self._rebuild_with_positions_locked(keep_positions)
                self._persist_locked()
            return deleted

    def refresh(self) -> None:
        """No-op for FAISS because writes persist synchronously."""
        return

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        *,
        top_k: int = 6,
        candidate_k: int = 24,
        filters: MetadataFilter | None = None,
    ) -> list[SearchHit]:
        """Run exact cosine k-NN + BM25 scoring with metadata filtering, fused via RRF."""
        if top_k <= 0:
            return []
        q_vec = l2_normalize(np.asarray(query_embedding, dtype=np.float32).reshape(-1))
        if q_vec.shape[0] != self.dimension:
            raise ValueError(
                f"Expected query embedding dim {self.dimension}, got {q_vec.shape[0]}"
            )

        with self._lock:
            total = len(self._records)
            if total == 0:
                return []

            active_filter = filters if (filters and not filters.is_empty()) else None
            if active_filter is not None:
                eligible_positions = [
                    idx for idx, rec in enumerate(self._records) if active_filter.matches(rec)
                ]
                if not eligible_positions:
                    return []
                eligible_set = set(eligible_positions)
            else:
                eligible_positions = list(range(total))
                eligible_set = None

            effective_k = max(candidate_k, top_k)
            search_k = total if eligible_set is not None else min(effective_k, total)
            q_matrix = np.ascontiguousarray(q_vec.reshape(1, -1), dtype=np.float32)
            raw_scores, raw_indices = self._index.search(q_matrix, search_k)

            dense_score_by_id: dict[str, float] = {}
            dense_ranking: list[tuple[str, float]] = []
            for score, idx in zip(raw_scores[0], raw_indices[0]):
                if idx < 0:
                    continue
                if eligible_set is not None and idx not in eligible_set:
                    continue
                cid = self._records[idx]["chunk_id"]
                sim = float(score)
                dense_score_by_id[cid] = sim
                dense_ranking.append((cid, sim))
                if len(dense_ranking) >= effective_k:
                    break

            bm25_score_by_id: dict[str, float] = {}
            bm25_ranking: list[tuple[str, float]] = []
            query_tokens = _tokenize(query_text)
            if query_tokens:
                bm25 = self._ensure_bm25_locked()
                if bm25 is not None:
                    scores = bm25.get_scores(query_tokens)
                    candidates = [
                        (pos, float(scores[pos]))
                        for pos in eligible_positions
                        if float(scores[pos]) > 0.0
                    ]
                    candidates.sort(key=lambda pair: (-pair[1], pair[0]))
                    for pos, b_score in candidates[:effective_k]:
                        cid = self._records[pos]["chunk_id"]
                        bm25_score_by_id[cid] = b_score
                        bm25_ranking.append((cid, b_score))

            fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], rrf_k=self.rrf_k)

            results: list[SearchHit] = []
            for cid, rrf_score in fused[:top_k]:
                pos = self._id_to_pos[cid]
                rec = self._records[pos]
                # Ensure BM25-only hits carry their true cosine score for grounding checks.
                if cid in dense_score_by_id:
                    dense_sim = dense_score_by_id[cid]
                else:
                    vec = self._index.reconstruct(pos)
                    dense_sim = float(np.dot(vec, q_vec))
                results.append(
                    SearchHit(
                        chunk_id=cid,
                        doc_id=str(rec.get("doc_id", "")),
                        file_name=str(rec.get("file_name", "")),
                        source=str(rec.get("source", "gdrive")),
                        mime_type=str(rec.get("mime_type", "")),
                        modified_time=str(rec.get("modified_time", "")),
                        page=int(rec.get("page", 1)),
                        chunk_index=int(rec.get("chunk_index", 0)),
                        chunk_text=str(rec.get("chunk_text", "")),
                        score=float(rrf_score),
                        dense_score=dense_sim,
                        bm25_score=bm25_score_by_id.get(cid, 0.0),
                        web_view_link=rec.get("web_view_link"),
                    )
                )
            return results

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "faiss",
                "status": "green",
                "index_dir": str(self.index_dir),
                "vectors": int(self._index.ntotal),
            }
