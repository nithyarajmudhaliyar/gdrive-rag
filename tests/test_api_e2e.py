"""End-to-end API tests covering exact API contracts, caching, filters, grounding, and LLM retries."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.connectors.base import TEXT_PLAIN_MIME, DriveFile
from app.connectors.gdrive import GoogleDriveConnector
from app.connectors.state_store import SyncStateStore
from app.embedding.sentence_transformer import SentenceTransformerEmbedder
from app.main import create_app
from app.search.faiss_store import FaissVectorStore
from app.search.llm import (
    REFUSAL_MESSAGE,
    GeminiLLMProvider,
    LLMResponse,
    OpenAILLMProvider,
    StubLLMProvider,
)
from app.search.rag_pipeline import RAGPipeline

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
DIM = 384
_TOK_RE = re.compile(r"[a-z0-9]+")


class _FakeSentenceModel:
    """Minimal SentenceTransformer-compatible encoder for offline E2E testing."""

    def __init__(self) -> None:
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return DIM

    def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
        self.encode_calls += 1
        rows = []
        for text in texts:
            vec = np.zeros(DIM, dtype=np.float32)
            for token in _TOK_RE.findall(text.lower()):
                if len(token) <= 2:
                    continue
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % DIM
                vec[idx] += 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm > 1e-12 else vec)
        return np.vstack(rows).astype(np.float32)


class _SampleDriveConnector:
    def __init__(self) -> None:
        self.items: dict[str, tuple[DriveFile, bytes]] = {}

    def put(
        self,
        doc_id: str,
        file_name: str,
        content: bytes,
        modified_time: str,
        md5_checksum: str,
    ) -> None:
        df = DriveFile(
            doc_id=doc_id,
            file_name=file_name,
            mime_type=TEXT_PLAIN_MIME,
            modified_time=modified_time,
            md5_checksum=md5_checksum,
            web_view_link=f"https://drive.google.com/file/d/{doc_id}/view",
        )
        self.items[doc_id] = (df, content)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        return [pair[0] for pair in self.items.values()]

    def download_file(self, drive_file: DriveFile) -> bytes:
        return self.items[drive_file.doc_id][1]


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/sync-status/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.02)
    raise AssertionError(f"Sync job {job_id} did not finish within {timeout_s}s")


def _make_app(
    tmp_path: Path,
    connector: _SampleDriveConnector,
    llm: StubLLMProvider,
    *,
    similarity_threshold: float = 0.15,
):
    settings = Settings(
        storage_dir=tmp_path / "storage",
        raw_docs_dir=tmp_path / "storage" / "raw_docs",
        state_db_path=tmp_path / "storage" / "sync_state.db",
        faiss_dir=tmp_path / "storage" / "faiss",
        gdrive_folder_id="sample-folder",
        embedding_dim=DIM,
        similarity_threshold=similarity_threshold,
        warmup_on_startup=True,
        preload_embedder_on_startup=False,
    )
    settings.ensure_directories()
    embedder = SentenceTransformerEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=DIM,
        query_instruction="",
        query_cache_size=64,
        model=_FakeSentenceModel(),
    )
    pipeline = RAGPipeline(
        settings=settings,
        connector=connector,
        state_store=SyncStateStore(settings.state_db_path),
        embedder=embedder,
        vector_store=FaissVectorStore(index_dir=settings.faiss_dir, dimension=DIM),
        llm=llm,
    )
    return create_app(settings=settings, pipeline=pipeline), pipeline


def test_default_similarity_threshold_is_042() -> None:
    assert Settings(warmup_on_startup=False).similarity_threshold == 0.42


def test_ui_and_static_assets_served(tmp_path: Path) -> None:
    connector = _SampleDriveConnector()
    app, _pipeline = _make_app(tmp_path, connector, StubLLMProvider())
    with TestClient(app) as client:
        root = client.get("/", follow_redirects=False)
        assert root.status_code in {302, 307}
        assert root.headers["location"] == "/ui"

        ui = client.get("/ui")
        assert ui.status_code == 200
        assert "text/html" in ui.headers["content-type"]
        assert "Google Drive RAG Engine" in ui.text

        css = client.get("/static/styles.css")
        assert css.status_code == 200

        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert "innerHTML" not in js.text
        assert "outerHTML" not in js.text
        assert "insertAdjacentHTML" not in js.text

        # Existing /health schema remains untouched.
        assert client.get("/health").json() == {
            "status": "ok",
            "vector_store": "faiss",
            "documents_indexed": 0,
            "sync_version": 0,
        }


def test_api_e2e_sync_wait_async_ask_cache_invalidation_filters_and_refusal(
    tmp_path: Path,
) -> None:
    connector = _SampleDriveConnector()
    for idx, fname in enumerate(
        ("refund_policy.txt", "compliance_sop.txt", "leave_and_remote_policy.txt"),
        start=1,
    ):
        raw = (SAMPLE_DOCS_DIR / fname).read_bytes()
        connector.put(
            doc_id=f"doc-{idx}",
            file_name=fname,
            content=raw,
            modified_time="2026-01-15T00:00:00Z",
            md5_checksum=hashlib.md5(raw).hexdigest(),
        )

    llm = StubLLMProvider()
    app, pipeline = _make_app(tmp_path, connector, llm)
    with TestClient(app) as client:
        # Exact GET /health schema before sync.
        health0 = client.get("/health")
        assert health0.status_code == 200
        assert health0.json() == {
            "status": "ok",
            "vector_store": "faiss",
            "documents_indexed": 0,
            "sync_version": 0,
        }

        # Async sync with no body returns HTTP 202 and queued message.
        sync_resp = client.post("/sync-drive")
        assert sync_resp.status_code == 202
        sync_body = sync_resp.json()
        assert set(sync_body.keys()) == {"job_id", "status", "message"}
        assert sync_body["status"] == "queued"
        assert sync_body["message"] == "Sync job started"

        job_done = _wait_for_job(client, sync_body["job_id"])
        assert job_done["status"] == "completed"
        assert job_done["added"] == 3
        assert job_done["updated"] == 0
        assert job_done["skipped"] == 0
        assert job_done["deleted"] == 0
        assert job_done["chunks_indexed"] > 0
        assert job_done["sync_version"] == 1
        assert job_done["errors"] == []
        assert job_done["duration_ms"] >= 0

        # Documents inventory endpoint.
        docs_resp = client.get("/documents")
        assert docs_resp.status_code == 200
        docs_json = docs_resp.json()
        assert docs_json["total"] == 3
        assert docs_json["sync_version"] == 1
        for doc in docs_json["documents"]:
            assert {
                "doc_id",
                "file_name",
                "mime_type",
                "modified_time",
                "chunk_count",
                "synced_at",
            }.issubset(doc.keys())

        # Minimal POST /ask payload {"query": "..."} -> cache miss then cache hit.
        query = "How many business days do credit card refunds take?"
        ask1 = client.post("/ask", json={"query": query})
        assert ask1.status_code == 200
        body1 = ask1.json()
        assert set(body1.keys()) == {"answer", "sources", "citations", "cached"}
        assert body1["cached"] is False
        assert "refund_policy.txt" in body1["sources"]
        assert len(body1["sources"]) == len(set(body1["sources"]))  # deduplicated
        assert len(body1["citations"]) >= 1
        assert set(body1["citations"][0].keys()) == {
            "doc_id",
            "file_name",
            "chunk_index",
            "page",
            "score",
            "excerpt",
        }

        ask2 = client.post("/ask", json={"query": query})
        assert ask2.status_code == 200
        body2 = ask2.json()
        assert body2["cached"] is True
        assert body2["answer"] == body1["answer"]
        assert body2["sources"] == body1["sources"]
        assert body2["citations"] == body1["citations"]

        # List-valued metadata filter (`file_name: [...]`) + single-value `source`.
        ask_filtered = client.post(
            "/ask",
            json={
                "query": query,
                "top_k": 5,
                "filters": {
                    "file_name": ["refund_policy.txt"],
                    "doc_id": None,
                    "mime_type": None,
                    "source": "gdrive",
                },
            },
        )
        assert ask_filtered.status_code == 200
        filtered_body = ask_filtered.json()
        assert filtered_body["cached"] is False
        assert filtered_body["sources"] == ["refund_policy.txt"]
        assert all(c["file_name"] == "refund_policy.txt" for c in filtered_body["citations"])
        assert pipeline.embedder.cache_info()["hits"] >= 1

        # Out-of-scope query triggers pre-LLM refusal gate (LLM call count unchanged).
        calls_before = llm.call_count
        refusal = client.post(
            "/ask",
            json={"query": "What quantum propellant powers Martian submarines?"},
        )
        assert refusal.status_code == 200
        assert refusal.json() == {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "citations": [],
            "cached": False,
        }
        assert llm.call_count == calls_before

        # Unmatched metadata filter also refuses without calling LLM.
        calls_before = llm.call_count
        no_match = client.post(
            "/ask",
            json={
                "query": query,
                "filters": {"doc_id": "does-not-exist"},
            },
        )
        assert no_match.status_code == 200
        assert no_match.json() == {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "citations": [],
            "cached": False,
        }
        assert llm.call_count == calls_before

        # Update file and trigger blocking sync (wait=true -> HTTP 200 full report).
        updated_refund = (
            (SAMPLE_DOCS_DIR / "refund_policy.txt")
            .read_text(encoding="utf-8")
            .replace("5 to 7 business days", "3 to 5 business days")
            .encode("utf-8")
        )
        connector.put(
            doc_id="doc-1",
            file_name="refund_policy.txt",
            content=updated_refund,
            modified_time="2026-02-01T00:00:00Z",
            md5_checksum=hashlib.md5(updated_refund).hexdigest(),
        )
        sync2 = client.post(
            "/sync-drive",
            json={"folder_id": None, "force_full_sync": False, "wait": True},
        )
        assert sync2.status_code == 200
        report2 = sync2.json()
        assert set(report2.keys()) == {
            "job_id",
            "status",
            "added",
            "updated",
            "skipped",
            "deleted",
            "chunks_indexed",
            "sync_version",
            "errors",
            "duration_ms",
        }
        assert report2["status"] == "completed"
        assert report2["updated"] == 1
        assert report2["skipped"] == 2
        assert report2["sync_version"] == 2

        # Previously cached query is automatically invalidated by sync_version bump.
        ask3 = client.post("/ask", json={"query": query})
        assert ask3.status_code == 200
        body3 = ask3.json()
        assert body3["cached"] is False
        assert "3 to 5 business days" in body3["answer"]

        # GET /health reflects updated document count and sync_version.
        assert client.get("/health").json() == {
            "status": "ok",
            "vector_store": "faiss",
            "documents_indexed": 3,
            "sync_version": 2,
        }

        # Error handling checks.
        assert client.get("/sync-status/missing-job").status_code == 404
        assert client.post("/ask", json={"query": "   "}).status_code == 422


def test_post_validation_strips_hallucinated_citations(tmp_path: Path) -> None:
    connector = _SampleDriveConnector()
    raw = (SAMPLE_DOCS_DIR / "refund_policy.txt").read_bytes()
    connector.put("doc-1", "refund_policy.txt", raw, "2026-01-15T00:00:00Z", "m1")

    partial_llm = StubLLMProvider(
        handler=lambda _q, _h: LLMResponse(
            answer="Full refund within 30 calendar days.",
            answered_from_context=True,
            cited_files=["refund_policy.txt", "invented_secret.pdf"],
        )
    )
    app, _pipeline = _make_app(tmp_path / "partial", connector, partial_llm)
    with TestClient(app) as client:
        assert client.post("/sync-drive", json={"wait": True}).status_code == 200
        body = client.post("/ask", json={"query": "What is the refund window?"}).json()
        assert body["sources"] == ["refund_policy.txt"]
        assert {c["file_name"] for c in body["citations"]} == {"refund_policy.txt"}

    bad_llm = StubLLMProvider(
        handler=lambda _q, _h: LLMResponse(
            answer="Made up fact.",
            answered_from_context=True,
            cited_files=["ghost_file.pdf"],
        )
    )
    app2, _pipeline2 = _make_app(tmp_path / "total", connector, bad_llm)
    with TestClient(app2) as client:
        assert client.post("/sync-drive", json={"wait": True}).status_code == 200
        body = client.post("/ask", json={"query": "What is the refund window?"}).json()
        assert body == {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "citations": [],
            "cached": False,
        }


def test_missing_folder_id_returns_400_and_missing_creds_returns_503(tmp_path: Path) -> None:
    # 1. Missing GDRIVE_FOLDER_ID -> HTTP 400
    settings = Settings(
        storage_dir=tmp_path / "s1",
        raw_docs_dir=tmp_path / "s1" / "raw_docs",
        state_db_path=tmp_path / "s1" / "sync_state.db",
        faiss_dir=tmp_path / "s1" / "faiss",
        gdrive_folder_id="",
        embedding_dim=DIM,
        warmup_on_startup=False,
    )
    settings.ensure_directories()
    pipeline = RAGPipeline(
        settings=settings,
        connector=_SampleDriveConnector(),
        state_store=SyncStateStore(settings.state_db_path),
        embedder=SentenceTransformerEmbedder(dimension=DIM, model=_FakeSentenceModel()),
        vector_store=FaissVectorStore(index_dir=settings.faiss_dir, dimension=DIM),
        llm=StubLLMProvider(),
    )
    with TestClient(create_app(settings=settings, pipeline=pipeline)) as client:
        assert client.post("/sync-drive").status_code == 400

    # 2. Missing Service Account credentials file -> HTTP 503
    settings2 = Settings(
        storage_dir=tmp_path / "s2",
        raw_docs_dir=tmp_path / "s2" / "raw_docs",
        state_db_path=tmp_path / "s2" / "sync_state.db",
        faiss_dir=tmp_path / "s2" / "faiss",
        gdrive_folder_id="some-folder",
        gdrive_auth_mode="service_account",
        gdrive_service_account_file=str(tmp_path / "missing_sa.json"),
        embedding_dim=DIM,
        warmup_on_startup=False,
    )
    settings2.ensure_directories()
    pipeline2 = RAGPipeline(
        settings=settings2,
        connector=GoogleDriveConnector(
            auth_mode="service_account",
            default_folder_id="some-folder",
            service_account_file=str(tmp_path / "missing_sa.json"),
        ),
        state_store=SyncStateStore(settings2.state_db_path),
        embedder=SentenceTransformerEmbedder(dimension=DIM, model=_FakeSentenceModel()),
        vector_store=FaissVectorStore(index_dir=settings2.faiss_dir, dimension=DIM),
        llm=StubLLMProvider(),
    )
    with TestClient(create_app(settings=settings2, pipeline=pipeline2)) as client:
        resp = client.post("/sync-drive", json={})
        assert resp.status_code == 503
        assert "not found" in resp.json()["detail"].lower()


def test_gemini_and_openai_providers_retry_on_429_and_503() -> None:
    from app.search.base import SearchHit

    sample_hit = SearchHit(
        chunk_id="c1",
        doc_id="d1",
        file_name="refund_policy.txt",
        source="gdrive",
        mime_type=TEXT_PLAIN_MIME,
        modified_time="2026-01-01T00:00:00Z",
        page=1,
        chunk_index=0,
        chunk_text="30-day refund window.",
        score=0.03,
        dense_score=0.85,
    )

    class _RateLimitErr(RuntimeError):
        status_code = 429

    class _UnavailableErr(RuntimeError):
        code = 503

    gemini_client = MagicMock()
    ok_resp = MagicMock()
    ok_resp.parsed = None
    ok_resp.text = (
        '{"answer": "30-day refund window.", '
        '"answered_from_context": true, '
        '"cited_files": ["refund_policy.txt"]}'
    )
    gemini_client.models.generate_content.side_effect = [
        _RateLimitErr("429 too many requests"),
        _UnavailableErr("503 service unavailable"),
        ok_resp,
    ]
    gemini = GeminiLLMProvider(
        model="gemini-2.5-flash",
        max_retries=3,
        retry_base_delay=0.0,
        client=gemini_client,
    )
    g_out = gemini.generate_grounded_answer("refund window?", [sample_hit])
    assert g_out.answered_from_context is True
    assert g_out.cited_files == ["refund_policy.txt"]
    assert gemini_client.models.generate_content.call_count == 3

    openai_client = MagicMock()
    parsed_msg = MagicMock()
    parsed_msg.parsed = LLMResponse(
        answer="30-day refund window.",
        answered_from_context=True,
        cited_files=["refund_policy.txt"],
    )
    choice = MagicMock()
    choice.message = parsed_msg
    completion = MagicMock()
    completion.choices = [choice]
    openai_client.beta.chat.completions.parse.side_effect = [
        _RateLimitErr("429"),
        completion,
    ]
    oai = OpenAILLMProvider(
        model="gpt-4o-mini",
        max_retries=2,
        retry_base_delay=0.0,
        client=openai_client,
    )
    o_out = oai.generate_grounded_answer("refund window?", [sample_hit])
    assert o_out.answered_from_context is True
    assert openai_client.beta.chat.completions.parse.call_count == 2
