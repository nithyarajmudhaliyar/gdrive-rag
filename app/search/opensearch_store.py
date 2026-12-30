"""OpenSearch hybrid vector store (Lucene HNSW k-NN + BM25 fused via RRF)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from app.processing.chunker import Chunk
from app.search.base import MetadataFilter, SearchHit, reciprocal_rank_fusion

logger = logging.getLogger(__name__)


def opensearch_cosine_score_to_similarity(raw_score: float) -> float:
    """Convert OpenSearch Lucene cosinesimil score (1 + cos) / 2 back to cosine [-1, 1]."""
    return max(-1.0, min(1.0, (2.0 * float(raw_score)) - 1.0))


class OpenSearchVectorStore:
    """OpenSearch backend with native metadata pre-filtering and RRF hybrid search."""

    def __init__(
        self,
        *,
        host: str = "localhost",
        port: int = 9200,
        index_name: str = "gdrive_rag_chunks",
        dimension: int = 384,
        use_ssl: bool = False,
        verify_certs: bool = False,
        username: str | None = None,
        password: str | None = None,
        timeout: int = 30,
        rrf_k: int = 60,
        client: Any | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.index_name = index_name
        self.dimension = dimension
        self.use_ssl = use_ssl
        self.verify_certs = verify_certs
        self.username = username
        self.password = password
        self.timeout = timeout
        self.rrf_k = rrf_k
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        from opensearchpy import OpenSearch

        http_auth = (
            (self.username, self.password)
            if self.username and self.password
            else None
        )
        self._client = OpenSearch(
            hosts=[{"host": self.host, "port": self.port}],
            http_auth=http_auth,
            use_ssl=self.use_ssl,
            verify_certs=self.verify_certs,
            ssl_show_warn=False,
            timeout=self.timeout,
            max_retries=2,
            retry_on_timeout=True,
        )
        return self._client

    def build_index_body(self) -> dict[str, Any]:
        """Build OpenSearch index settings and mappings with Lucene HNSW knn_vector."""
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_shards": 1,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "file_name": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "mime_type": {"type": "keyword"},
                    "modified_time": {
                        "type": "date",
                        "format": "strict_date_optional_time||epoch_millis",
                    },
                    "page": {"type": "integer"},
                    "chunk_index": {"type": "integer"},
                    "web_view_link": {"type": "keyword"},
                    "chunk_text": {"type": "text", "analyzer": "english"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                            "parameters": {"ef_construction": 128, "m": 16},
                        },
                    },
                }
            },
        }

    @staticmethod
    def build_filter_clauses(filters: MetadataFilter | None) -> list[dict[str, Any]]:
        """Build exact-match OpenSearch term/terms filter clauses from MetadataFilter."""
        if filters is None or filters.is_empty():
            return []
        clauses: list[dict[str, Any]] = []
        for field_name, values in sorted(filters.to_dict().items()):
            if len(values) == 1:
                clauses.append({"term": {field_name: values[0]}})
            else:
                clauses.append({"terms": {field_name: values}})
        return clauses

    def build_bm25_query(
        self,
        query_text: str,
        *,
        candidate_k: int,
        filters: MetadataFilter | None = None,
    ) -> dict[str, Any]:
        """Build a filtered BM25 lexical search DSL query."""
        bool_clause: dict[str, Any] = {
            "must": [{"match": {"chunk_text": {"query": query_text}}}],
        }
        filter_clauses = self.build_filter_clauses(filters)
        if filter_clauses:
            bool_clause["filter"] = filter_clauses
        return {
            "size": candidate_k,
            "_source": {"excludes": ["embedding"]},
            "query": {"bool": bool_clause},
        }

    def build_knn_query(
        self,
        query_embedding: list[float],
        *,
        candidate_k: int,
        filters: MetadataFilter | None = None,
    ) -> dict[str, Any]:
        """Build a Lucene k-NN query with native pre-filtering."""
        knn_clause: dict[str, Any] = {
            "vector": query_embedding,
            "k": candidate_k,
        }
        filter_clauses = self.build_filter_clauses(filters)
        if filter_clauses:
            knn_clause["filter"] = {"bool": {"filter": filter_clauses}}
        return {
            "size": candidate_k,
            "_source": {"excludes": ["embedding"]},
            "query": {"knn": {"embedding": knn_clause}},
        }

    def ensure_index(self) -> None:
        """Create the OpenSearch index if it does not already exist."""
        client = self._get_client()
        if not client.indices.exists(index=self.index_name):
            client.indices.create(index=self.index_name, body=self.build_index_body())
            logger.info("Created OpenSearch index %s (dim=%d)", self.index_name, self.dimension)

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray) -> int:
        """Bulk-upsert chunk documents and embeddings into OpenSearch."""
        if not chunks:
            return 0
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape != (len(chunks), self.dimension):
            raise ValueError(
                f"Expected embeddings shape ({len(chunks)}, {self.dimension}), got {matrix.shape}"
            )

        from opensearchpy import helpers

        client = self._get_client()
        actions = []
        for chunk, vec in zip(chunks, matrix):
            doc = chunk.to_metadata()
            doc["embedding"] = vec.tolist()
            actions.append(
                {
                    "_op_type": "index",
                    "_index": self.index_name,
                    "_id": chunk.chunk_id,
                    "_source": doc,
                }
            )

        success_count, errors = helpers.bulk(
            client,
            actions,
            refresh=True,
            raise_on_error=False,
        )
        if errors:
            raise RuntimeError(f"OpenSearch bulk upsert reported errors: {errors[:3]}")
        return int(success_count)

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all OpenSearch chunk documents matching doc_id."""
        client = self._get_client()
        response = client.delete_by_query(
            index=self.index_name,
            body={"query": {"term": {"doc_id": doc_id}}},
            refresh=True,
            conflicts="proceed",
        )
        return int(response.get("deleted", 0))

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        *,
        top_k: int = 6,
        candidate_k: int = 24,
        filters: MetadataFilter | None = None,
    ) -> list[SearchHit]:
        """Execute BM25 and k-NN searches with metadata pre-filtering and fuse via RRF."""
        if top_k <= 0:
            return []
        client = self._get_client()
        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q_vec.shape[0] != self.dimension:
            raise ValueError(
                f"Expected query embedding dim {self.dimension}, got {q_vec.shape[0]}"
            )

        effective_k = max(candidate_k, top_k)
        knn_body = self.build_knn_query(
            q_vec.tolist(),
            candidate_k=effective_k,
            filters=filters,
        )
        bm25_body = self.build_bm25_query(
            query_text,
            candidate_k=effective_k,
            filters=filters,
        )

        knn_resp = client.search(index=self.index_name, body=knn_body)
        bm25_resp = (
            client.search(index=self.index_name, body=bm25_body)
            if query_text.strip()
            else {"hits": {"hits": []}}
        )

        docs_by_id: dict[str, dict[str, Any]] = {}
        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        knn_ranking: list[tuple[str, float]] = []
        bm25_ranking: list[tuple[str, float]] = []

        for hit in knn_resp.get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            cid = str(src.get("chunk_id") or hit.get("_id"))
            docs_by_id[cid] = src
            sim = opensearch_cosine_score_to_similarity(float(hit.get("_score", 0.0)))
            dense_scores[cid] = sim
            knn_ranking.append((cid, sim))

        for hit in bm25_resp.get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            cid = str(src.get("chunk_id") or hit.get("_id"))
            docs_by_id.setdefault(cid, src)
            bm25_val = float(hit.get("_score", 0.0))
            bm25_scores[cid] = bm25_val
            bm25_ranking.append((cid, bm25_val))

        if not docs_by_id:
            return []

        fused = reciprocal_rank_fusion([knn_ranking, bm25_ranking], rrf_k=self.rrf_k)
        results: list[SearchHit] = []
        for cid, rrf_score in fused[:top_k]:
            src = docs_by_id[cid]
            results.append(
                SearchHit(
                    chunk_id=cid,
                    doc_id=str(src.get("doc_id", "")),
                    file_name=str(src.get("file_name", "")),
                    source=str(src.get("source", "gdrive")),
                    mime_type=str(src.get("mime_type", "")),
                    modified_time=str(src.get("modified_time", "")),
                    page=int(src.get("page", 1)),
                    chunk_index=int(src.get("chunk_index", 0)),
                    chunk_text=str(src.get("chunk_text", "")),
                    score=float(rrf_score),
                    dense_score=dense_scores.get(cid, 0.0),
                    bm25_score=bm25_scores.get(cid, 0.0),
                    web_view_link=src.get("web_view_link"),
                )
            )
        return results

    def count(self) -> int:
        """Return total number of chunks in the OpenSearch index."""
        client = self._get_client()
        if not client.indices.exists(index=self.index_name):
            return 0
        resp = client.count(index=self.index_name)
        return int(resp.get("count", 0))

    def health_check(self) -> dict[str, Any]:
        """Query OpenSearch cluster health."""
        try:
            client = self._get_client()
            health = client.cluster.health()
            return {
                "backend": "opensearch",
                "status": health.get("status", "unknown"),
                "index": self.index_name,
                "cluster_name": health.get("cluster_name"),
            }
        except Exception as exc:
            return {
                "backend": "opensearch",
                "status": "unhealthy",
                "index": self.index_name,
                "error": str(exc),
            }
