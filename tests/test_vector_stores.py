"""Tests for persistent FAISS + BM25 store and mocked OpenSearch query builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from app.connectors.base import PDF_MIME, TEXT_PLAIN_MIME
from app.processing.chunker import Chunk
from app.search.base import MetadataFilter, reciprocal_rank_fusion
from app.search.faiss_store import FaissVectorStore
from app.search.opensearch_store import (
    OpenSearchVectorStore,
    opensearch_cosine_score_to_similarity,
)


def _basis_vec(idx: int, dim: int = 8) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[idx] = 1.0
    return vec


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    file_name: str,
    text: str,
    *,
    mime_type: str = TEXT_PLAIN_MIME,
    source: str = "gdrive",
    modified_time: str = "2026-01-01T00:00:00Z",
    page: int = 1,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        chunk_text=text,
        doc_id=doc_id,
        file_name=file_name,
        source=source,
        mime_type=mime_type,
        modified_time=modified_time,
        page=page,
        chunk_index=chunk_index,
    )


def test_faiss_upsert_persist_delete_hybrid_and_filters(tmp_path: Path) -> None:
    store_dir = tmp_path / "faiss"
    store = FaissVectorStore(index_dir=store_dir, dimension=8, rrf_k=60)

    chunks = [
        _make_chunk("c1", "d1", "refund_policy.txt", "Credit card refunds take 5 to 7 business days."),
        _make_chunk("c2", "d1", "refund_policy.txt", "Annual plans allow prorated refunds after day 30."),
        _make_chunk("c3", "d2", "security_sop.pdf", "AES-256 encryption and 1-hour incident SLA.", mime_type=PDF_MIME),
        _make_chunk("c4", "d3", "external_note.txt", "Unrelated note about coffee beans.", source="manual"),
    ]
    vecs = np.vstack([_basis_vec(0), _basis_vec(1), _basis_vec(2), _basis_vec(0)]).astype(np.float32)

    upsert_res = store.upsert_chunks(chunks, vecs)
    assert upsert_res.indexed_count == 4
    assert upsert_res.failed_doc_errors == {}
    assert store.count() == 4
    assert (store_dir / "index.faiss").is_file()
    assert (store_dir / "metadata.json").is_file()

    # Re-upsert c1 idempotently (no duplicate count growth).
    updated_c1 = _make_chunk(
        "c1",
        "d1",
        "refund_policy.txt",
        "Credit card refunds take 5 to 7 business days after approval.",
    )
    store.upsert_chunks([updated_c1], _basis_vec(0).reshape(1, -1))
    assert store.count() == 4

    # Reload from disk and verify data survived.
    reloaded = FaissVectorStore(index_dir=store_dir, dimension=8, rrf_k=60)
    assert reloaded.count() == 4

    # Hybrid search combines vector similarity + BM25 lexical match.
    hits = reloaded.hybrid_search("business days refunds", _basis_vec(0), top_k=3)
    assert hits[0].chunk_id == "c1"
    assert hits[0].bm25_score > 0
    assert np.isclose(hits[0].dense_score, 1.0, atol=1e-5)

    # Filter by doc_id, file_name, mime_type, and source individually.
    by_mime = reloaded.hybrid_search(
        "encryption SLA",
        _basis_vec(0),  # deliberately point dense vector elsewhere
        top_k=5,
        filters=MetadataFilter(mime_type=PDF_MIME),
    )
    assert [h.chunk_id for h in by_mime] == ["c3"]

    by_file = reloaded.hybrid_search(
        "refunds",
        _basis_vec(2),
        top_k=5,
        filters=MetadataFilter(file_name=["refund_policy.txt"]),
    )
    assert {h.file_name for h in by_file} == {"refund_policy.txt"}
    assert len(by_file) == 2

    by_multi_file = reloaded.hybrid_search(
        "encryption refunds",
        _basis_vec(0),
        top_k=5,
        filters=MetadataFilter(file_name=["refund_policy.txt", "security_sop.pdf"]),
    )
    assert {h.file_name for h in by_multi_file} == {"refund_policy.txt", "security_sop.pdf"}

    by_doc = reloaded.hybrid_search(
        "coffee",
        _basis_vec(0),
        top_k=5,
        filters=MetadataFilter(doc_id="d3"),
    )
    assert [h.chunk_id for h in by_doc] == ["c4"]

    by_source = reloaded.hybrid_search(
        "policy",
        _basis_vec(0),
        top_k=5,
        filters=MetadataFilter(source="gdrive"),
    )
    assert all(h.source == "gdrive" for h in by_source)
    assert all(h.chunk_id != "c4" for h in by_source)

    # Delete only stale chunks for d1 (keep c1, prune c2).
    assert reloaded.delete_stale_chunks("d1", ["c1"]) == 1
    assert reloaded.count() == 3
    assert reloaded.hybrid_search("prorated", _basis_vec(1), top_k=3, filters=MetadataFilter(doc_id="d1"))[0].chunk_id == "c1"

    # Delete remaining chunk for d1 by doc_id and reload.
    assert reloaded.delete_by_doc_id("d1") == 1
    assert reloaded.count() == 2
    reloaded.refresh()
    after_reload = FaissVectorStore(index_dir=store_dir, dimension=8, rrf_k=60)
    assert after_reload.count() == 2
    assert after_reload.hybrid_search(
        "refunds",
        _basis_vec(0),
        top_k=5,
        filters=MetadataFilter(doc_id="d1"),
    ) == []


def test_opensearch_mapping_query_builders_and_hybrid_rrf(caplog: Any) -> None:
    mock_client = MagicMock()
    mock_client.indices.exists.side_effect = [False, True]
    mock_client.delete_by_query.return_value = {"deleted": 2, "version_conflicts": 1}
    mock_client.mget.return_value = {
        "docs": [
            {
                "_id": "c_bm25_only",
                "found": True,
                "_source": {"embedding": [0.8, 0.6, 0.0, 0.0]},
            }
        ]
    }
    mock_client.search.side_effect = [
        # k-NN response (Lucene cosinesimil raw scores in [0, 1])
        {
            "hits": {
                "hits": [
                    {
                        "_id": "c1",
                        "_score": 0.9,  # -> cosine 0.8
                        "_source": {
                            "chunk_id": "c1",
                            "doc_id": "d1",
                            "file_name": "refund_policy.txt",
                            "source": "gdrive",
                            "mime_type": TEXT_PLAIN_MIME,
                            "modified_time": "2026-01-01T00:00:00Z",
                            "page": 1,
                            "chunk_index": 0,
                            "chunk_text": "30-day refund window",
                        },
                    },
                    {
                        "_id": "c2",
                        "_score": 0.75,  # -> cosine 0.5
                        "_source": {
                            "chunk_id": "c2",
                            "doc_id": "d1",
                            "file_name": "refund_policy.txt",
                            "source": "gdrive",
                            "mime_type": TEXT_PLAIN_MIME,
                            "modified_time": "2026-01-01T00:00:00Z",
                            "page": 2,
                            "chunk_index": 1,
                            "chunk_text": "Prorated refund",
                        },
                    },
                ]
            }
        },
        # BM25 response returns c2 (also in k-NN) and c_bm25_only (absent from k-NN)
        {
            "hits": {
                "hits": [
                    {
                        "_id": "c2",
                        "_score": 6.4,
                        "_source": {
                            "chunk_id": "c2",
                            "doc_id": "d1",
                            "file_name": "refund_policy.txt",
                            "source": "gdrive",
                            "mime_type": TEXT_PLAIN_MIME,
                            "modified_time": "2026-01-01T00:00:00Z",
                            "page": 2,
                            "chunk_index": 1,
                            "chunk_text": "Prorated refund",
                        },
                    },
                    {
                        "_id": "c_bm25_only",
                        "_score": 5.9,
                        "_source": {
                            "chunk_id": "c_bm25_only",
                            "doc_id": "d1",
                            "file_name": "compliance_sop.txt",
                            "source": "gdrive",
                            "mime_type": TEXT_PLAIN_MIME,
                            "modified_time": None,
                            "page": 1,
                            "chunk_index": 0,
                            "chunk_text": "SOP-SEC-014 incident SLA",
                        },
                    },
                ]
            }
        },
    ]

    store = OpenSearchVectorStore(index_name="test_idx", dimension=4, client=mock_client)
    body = store.build_index_body()
    assert body["settings"]["index"]["knn"] is True
    emb_mapping = body["mappings"]["properties"]["embedding"]
    assert emb_mapping["type"] == "knn_vector"
    assert emb_mapping["dimension"] == 4
    assert emb_mapping["method"]["engine"] == "lucene"
    assert emb_mapping["method"]["space_type"] == "cosinesimil"
    assert body["mappings"]["properties"]["chunk_text"]["type"] == "text"
    assert body["mappings"]["properties"]["doc_id"]["type"] == "keyword"
    assert body["mappings"]["properties"]["file_name"]["type"] == "keyword"
    assert body["mappings"]["properties"]["file_name"]["fields"]["text"]["type"] == "text"
    assert body["mappings"]["properties"]["mime_type"]["type"] == "keyword"
    assert body["mappings"]["properties"]["source"]["type"] == "keyword"

    store.ensure_index()
    mock_client.indices.create.assert_called_once()

    filt = MetadataFilter(
        file_name=["refund_policy.txt", "policy_v2.txt"],
        doc_id="d1",
        mime_type=TEXT_PLAIN_MIME,
        source="gdrive",
    )
    bm25_q = store.build_bm25_query("prorated refund", candidate_k=10, filters=filt)
    assert bm25_q["query"]["bool"]["must"] == [
        {
            "multi_match": {
                "query": "prorated refund",
                "fields": ["chunk_text^1", "file_name.text^0.5"],
            }
        }
    ]
    bm25_filters = bm25_q["query"]["bool"]["filter"]
    assert len(bm25_filters) == 4
    assert {"terms": {"file_name": ["refund_policy.txt", "policy_v2.txt"]}} in bm25_filters
    assert {"term": {"source": "gdrive"}} in bm25_filters

    knn_q = store.build_knn_query([1.0, 0.0, 0.0, 0.0], candidate_k=10, filters=filt)
    assert len(knn_q["query"]["knn"]["embedding"]["filter"]["bool"]["filter"]) == 4

    unfiltered_knn = store.build_knn_query([1.0, 0.0, 0.0, 0.0], candidate_k=10)
    assert "filter" not in unfiltered_knn["query"]["knn"]["embedding"]

    # Blank modified_time coerced to None; bulk uses refresh=False, stats_only=False;
    # per-item bulk error isolates bad doc d2 while healthy doc d1 succeeds.
    bulk_errors = [
        {
            "index": {
                "_id": "c_bad",
                "status": 400,
                "error": {"type": "mapper_parsing_exception", "reason": "bad field"},
            }
        }
    ]
    with patch("opensearchpy.helpers.bulk", return_value=(1, bulk_errors)) as mock_bulk:
        c_ok = _make_chunk("c_ok", "d1", "refund_policy.txt", "30-day window", modified_time="   ")
        c_bad = _make_chunk("c_bad", "d2", "broken.txt", "bad doc", modified_time="")
        result = store.upsert_chunks(
            [c_ok, c_bad],
            np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32),
        )
        assert result.indexed_count == 1
        assert "d2" in result.failed_doc_errors
        assert "d1" not in result.failed_doc_errors
        assert "mapper_parsing_exception" in result.failed_doc_errors["d2"]
        assert mock_bulk.call_args.kwargs["refresh"] is False
        assert mock_bulk.call_args.kwargs["raise_on_error"] is False
        assert mock_bulk.call_args.kwargs["stats_only"] is False
        sent_actions = mock_bulk.call_args.args[1]
        assert sent_actions[0]["_id"] == "c_ok"
        assert sent_actions[0]["_source"]["modified_time"] is None
        assert sent_actions[1]["_source"]["modified_time"] is None

    with caplog.at_level("WARNING"):
        assert store.delete_by_doc_id("d1") == 2
    assert any("version conflict" in rec.message for rec in caplog.records)
    assert mock_client.delete_by_query.call_args.kwargs["refresh"] is False
    assert mock_client.delete_by_query.call_args.kwargs["body"] == {
        "query": {"term": {"doc_id": "d1"}}
    }

    # Stale chunk deletion keeps only newly indexed chunk IDs for doc_id.
    store.delete_stale_chunks("d1", ["c_ok"])
    assert mock_client.delete_by_query.call_args.kwargs["body"] == {
        "query": {
            "bool": {
                "must": [{"term": {"doc_id": "d1"}}],
                "must_not": [{"ids": {"values": ["c_ok"]}}],
            }
        }
    }

    store.refresh()
    mock_client.indices.refresh.assert_called_once_with(index="test_idx")

    # Hybrid search backfills exact cosine score for BM25-only hit via mget.
    hits = store.hybrid_search(
        "SOP-SEC-014 refund",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=3,
        candidate_k=10,
        filters=filt,
    )
    assert len(hits) == 3
    by_id = {h.chunk_id: h for h in hits}
    assert hits[0].chunk_id == "c2"  # Rank 2 dense + Rank 1 BM25 > Rank 1 dense only
    assert np.isclose(by_id["c2"].dense_score, 0.5, atol=1e-5)
    assert np.isclose(by_id["c1"].dense_score, 0.8, atol=1e-5)
    assert np.isclose(by_id["c_bm25_only"].dense_score, 0.8, atol=1e-5)  # dot([0.8,0.6,0,0],[1,0,0,0])
    assert by_id["c_bm25_only"].modified_time == ""
    mock_client.mget.assert_called_once_with(
        index="test_idx",
        body={"ids": ["c_bm25_only"]},
        _source_includes=["embedding"],
    )
    assert np.isclose(opensearch_cosine_score_to_similarity(0.5), 0.0)
    assert np.isclose(opensearch_cosine_score_to_similarity(1.0), 1.0)
    assert mock_client.search.call_count == 2


def test_reciprocal_rank_fusion_orders_consensus_first() -> None:
    fused = reciprocal_rank_fusion(
        [
            [("a", 0.9), ("b", 0.8), ("c", 0.7)],
            [("c", 9.0), ("b", 8.0)],
        ],
        rrf_k=60,
    )
    # 1/61 + 1/63 = 124/3843 > 1/62 + 1/62 = 124/3844 > 1/61
    assert fused[0][0] == "c"
    assert fused[1][0] == "b"
    assert fused[2][0] == "a"
