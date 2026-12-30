"""Tests for incremental Drive sync, concurrency bounds, and Drive connector logic."""

from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.config import Settings
from app.connectors.base import DRIVE_FOLDER_MIME, GOOGLE_DOC_MIME, TEXT_PLAIN_MIME, DriveFile
from app.connectors.gdrive import GoogleDriveConnector
from app.connectors.state_store import SyncStateStore
from app.embedding.sentence_transformer import l2_normalize
from app.search.base import BulkUpsertResult
from app.search.faiss_store import FaissVectorStore
from app.search.llm import StubLLMProvider
from app.search.rag_pipeline import RAGPipeline

DIM = 384
_TOK_RE = re.compile(r"[a-z0-9]+")


class DeterministicHashEmbedder:
    """Fast offline embedder producing L2-normalized 384-dim feature-hashed vectors."""

    model_name = "test-hash-384"
    dimension = DIM

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(DIM, dtype=np.float32)
        for token in _TOK_RE.findall(text.lower()):
            idx = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % DIM
            vec[idx] += 1.0
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, DIM), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)

    def cache_info(self) -> dict[str, int]:
        return {"hits": 0, "misses": 0, "size": 0, "max_size": 0}


class FakeDriveConnector:
    """In-memory Drive connector tracking downloads and peak concurrency."""

    def __init__(self, download_delay: float = 0.0) -> None:
        self.files: dict[str, tuple[DriveFile, bytes]] = {}
        self.download_calls: list[str] = []
        self.fail_doc_ids: set[str] = set()
        self.download_delay = download_delay
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0

    def set_file(
        self,
        doc_id: str,
        file_name: str,
        content: bytes,
        *,
        mime_type: str = TEXT_PLAIN_MIME,
        modified_time: str = "2026-01-01T00:00:00Z",
        md5_checksum: str | None = None,
    ) -> DriveFile:
        df = DriveFile(
            doc_id=doc_id,
            file_name=file_name,
            mime_type=mime_type,
            modified_time=modified_time,
            md5_checksum=md5_checksum,
        )
        self.files[doc_id] = (df, content)
        return df

    def remove_file(self, doc_id: str) -> None:
        self.files.pop(doc_id, None)

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        return [pair[0] for pair in self.files.values()]

    def download_file(self, drive_file: DriveFile) -> bytes:
        with self._lock:
            self.download_calls.append(drive_file.doc_id)
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            if self.download_delay > 0:
                time.sleep(self.download_delay)
            if drive_file.doc_id in self.fail_doc_ids:
                raise RuntimeError("Simulated download failure")
            return self.files[drive_file.doc_id][1]
        finally:
            with self._lock:
                self._active -= 1


def _build_test_pipeline(
    tmp_path: Path,
    connector: FakeDriveConnector,
    *,
    max_concurrency: int = 2,
) -> RAGPipeline:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        raw_docs_dir=tmp_path / "storage" / "raw_docs",
        state_db_path=tmp_path / "storage" / "sync_state.db",
        faiss_dir=tmp_path / "storage" / "faiss",
        gdrive_folder_id="root-folder",
        embedding_dim=DIM,
        sync_max_concurrency=max_concurrency,
        warmup_on_startup=False,
    )
    settings.ensure_directories()
    state_store = SyncStateStore(settings.state_db_path)
    vector_store = FaissVectorStore(index_dir=settings.faiss_dir, dimension=DIM)
    return RAGPipeline(
        settings=settings,
        connector=connector,
        state_store=state_store,
        embedder=DeterministicHashEmbedder(),
        vector_store=vector_store,
        llm=StubLLMProvider(),
    )


def test_incremental_sync_add_skip_update_delete_and_force(tmp_path: Path) -> None:
    connector = FakeDriveConnector()
    connector.set_file(
        "d1",
        "refund_policy.txt",
        b"Full refund within 30 calendar days.",
        modified_time="2026-01-01T10:00:00Z",
        md5_checksum="aaa",
    )
    connector.set_file(
        "d2",
        "Compliance Doc",
        b"Annual security training due October 31.",
        mime_type=GOOGLE_DOC_MIME,
        modified_time="2026-01-02T10:00:00Z",
        md5_checksum=None,
    )
    connector.set_file(
        "d3",
        "legacy_notes.txt",
        b"Obsolete legacy deployment instructions.",
        modified_time="2026-01-03T10:00:00Z",
        md5_checksum="ccc",
    )

    pipeline = _build_test_pipeline(tmp_path, connector)
    try:
        # 1. Initial sync: adds all 3 files.
        job1 = pipeline.state_store.create_job(folder_id="root-folder")
        res1 = asyncio.run(pipeline.run_sync_job(job_id=job1.job_id, folder_id="root-folder"))
        assert res1.status == "completed"
        assert res1.added_count == 3
        assert res1.updated_count == 0
        assert res1.skipped_count == 0
        assert res1.deleted_count == 0
        assert res1.sync_version_before == 0
        assert res1.sync_version_after == 1
        assert pipeline.vector_store.count() == 3
        # Google Doc raw mirror gets .txt extension automatically.
        raw_names = {p.name for p in pipeline.settings.raw_docs_dir.iterdir()}
        assert "d1_refund_policy.txt" in raw_names
        assert "d2_Compliance_Doc.txt" in raw_names
        assert "d3_legacy_notes.txt" in raw_names

        # 2. Second sync with no changes: skips everything, sync_version unchanged.
        connector.download_calls.clear()
        job2 = pipeline.state_store.create_job(folder_id="root-folder")
        res2 = asyncio.run(pipeline.run_sync_job(job_id=job2.job_id, folder_id="root-folder"))
        assert res2.status == "completed"
        assert res2.added_count == 0
        assert res2.updated_count == 0
        assert res2.skipped_count == 3
        assert res2.deleted_count == 0
        assert res2.sync_version_after == 1
        assert connector.download_calls == []

        # 3. Third sync: d1 updated via md5, d2 unchanged, d3 deleted, d4 added.
        connector.download_calls.clear()
        connector.set_file(
            "d1",
            "refund_policy.txt",
            b"Extended refund within 45 calendar days.",
            modified_time="2026-01-01T10:00:00Z",  # same timestamp, changed MD5
            md5_checksum="aaa-v2",
        )
        connector.remove_file("d3")
        connector.set_file(
            "d4",
            "pto_policy.txt",
            b"Employees accrue 20 days of PTO annually.",
            modified_time="2026-01-04T10:00:00Z",
            md5_checksum="ddd",
        )
        job3 = pipeline.state_store.create_job(folder_id="root-folder")
        res3 = asyncio.run(pipeline.run_sync_job(job_id=job3.job_id, folder_id="root-folder"))
        assert res3.status == "completed"
        assert res3.added_count == 1
        assert res3.updated_count == 1
        assert res3.skipped_count == 1
        assert res3.deleted_count == 1
        assert res3.sync_version_after == 2
        assert sorted(connector.download_calls) == ["d1", "d4"]
        assert pipeline.vector_store.count() == 3
        assert not (pipeline.settings.raw_docs_dir / "d3_legacy_notes.txt").exists()

        # Verify updated chunk replaced old text in FAISS store.
        q_emb = pipeline.embedder.embed_query("45 calendar days refund")
        hits = pipeline.vector_store.hybrid_search("45 calendar days", q_emb, top_k=3)
        assert any("45 calendar days" in h.chunk_text for h in hits)
        assert all("30 calendar days" not in h.chunk_text for h in hits)

        # 4. Partial failure preserves existing state of failing updated doc.
        connector.download_calls.clear()
        connector.set_file(
            "d1",
            "refund_policy.txt",
            b"Should not replace old version when download fails.",
            modified_time="2026-01-05T10:00:00Z",
            md5_checksum="aaa-v3",
        )
        connector.fail_doc_ids.add("d1")
        job4 = pipeline.state_store.create_job(folder_id="root-folder")
        res4 = asyncio.run(pipeline.run_sync_job(job_id=job4.job_id, folder_id="root-folder"))
        assert res4.status == "completed"
        assert res4.failed_count == 1
        assert len(res4.errors) == 1
        assert pipeline.vector_store.count() == 3
        q_emb2 = pipeline.embedder.embed_query("45 calendar days refund")
        hits2 = pipeline.vector_store.hybrid_search("45 calendar days", q_emb2, top_k=3)
        assert any("45 calendar days" in h.chunk_text for h in hits2)

        # 5. Force full sync re-downloads all healthy files.
        connector.fail_doc_ids.clear()
        connector.download_calls.clear()
        job5 = pipeline.state_store.create_job(folder_id="root-folder", force_full_sync=True)
        res5 = asyncio.run(
            pipeline.run_sync_job(
                job_id=job5.job_id,
                folder_id="root-folder",
                force_full_sync=True,
            )
        )
        assert res5.status == "completed"
        assert res5.updated_count == 3
        assert sorted(connector.download_calls) == ["d1", "d2", "d4"]
    finally:
        pipeline.state_store.close()


def test_bounded_concurrency_semaphore(tmp_path: Path) -> None:
    connector = FakeDriveConnector(download_delay=0.05)
    for idx in range(6):
        connector.set_file(
            f"doc-{idx}",
            f"file_{idx}.txt",
            f"Document content number {idx} for concurrency verification.".encode("utf-8"),
            modified_time="2026-01-01T00:00:00Z",
            md5_checksum=f"hash-{idx}",
        )
    pipeline = _build_test_pipeline(tmp_path, connector, max_concurrency=2)
    try:
        job = pipeline.state_store.create_job(folder_id="root-folder")
        res = asyncio.run(pipeline.run_sync_job(job_id=job.job_id, folder_id="root-folder"))
        assert res.status == "completed"
        assert res.added_count == 6
        assert connector.max_active <= 2
    finally:
        pipeline.state_store.close()


def test_gdrive_connector_list_pagination_and_subfolders() -> None:
    recorded_queries: list[dict[str, Any]] = []

    class _FakeRequest:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def execute(self) -> dict[str, Any]:
            return self._payload

    class _FakeFilesResource:
        def list(self, **kwargs: Any) -> _FakeRequest:
            recorded_queries.append(kwargs)
            q = kwargs["q"]
            page_token = kwargs.get("pageToken")
            if "'root'" in q and page_token is None:
                return _FakeRequest(
                    {
                        "nextPageToken": "tok-2",
                        "files": [
                            {
                                "id": "f1",
                                "name": "alpha.txt",
                                "mimeType": TEXT_PLAIN_MIME,
                                "modifiedTime": "2026-01-01T00:00:00Z",
                                "md5Checksum": "111",
                            },
                            {
                                "id": "sub1",
                                "name": "Policies",
                                "mimeType": DRIVE_FOLDER_MIME,
                            },
                            {
                                "id": "img1",
                                "name": "logo.png",
                                "mimeType": "image/png",
                            },
                        ],
                    }
                )
            if "'root'" in q and page_token == "tok-2":
                return _FakeRequest(
                    {
                        "files": [
                            {
                                "id": "f2",
                                "name": "Handbook",
                                "mimeType": GOOGLE_DOC_MIME,
                                "modifiedTime": "2026-01-02T00:00:00Z",
                            }
                        ]
                    }
                )
            return _FakeRequest(
                {
                    "files": [
                        {
                            "id": "f3",
                            "name": "nested.pdf",
                            "mimeType": "application/pdf",
                            "modifiedTime": "2026-01-03T00:00:00Z",
                            "md5Checksum": "333",
                        }
                    ]
                }
            )

    class _FakeService:
        def files(self) -> _FakeFilesResource:
            return _FakeFilesResource()

    connector = GoogleDriveConnector(
        default_folder_id="root",
        include_subfolders=True,
        service=_FakeService(),
    )
    discovered = connector.list_files()
    assert [f.doc_id for f in discovered] == ["f1", "f2", "f3"]
    assert all("trashed = false" in call["q"] for call in recorded_queries)
    assert all(call["supportsAllDrives"] is True for call in recorded_queries)


def test_upsert_before_stale_delete_and_partial_bulk_failure_isolation(tmp_path: Path) -> None:
    events: list[str] = []

    class _SpyVectorStore:
        def __init__(self) -> None:
            self.fail_doc_ids: set[str] = set()

        def ensure_index(self) -> None:
            return

        def upsert_chunks(self, chunks: list[Any], _embeddings: np.ndarray) -> BulkUpsertResult:
            doc_ids = sorted({c.doc_id for c in chunks})
            events.append(f"upsert:{','.join(doc_ids)}")
            errors = {d: "simulated bulk failure" for d in doc_ids if d in self.fail_doc_ids}
            ok = sum(1 for c in chunks if c.doc_id not in self.fail_doc_ids)
            return BulkUpsertResult(indexed_count=ok, failed_doc_errors=errors)

        def delete_by_doc_id(self, doc_id: str) -> int:
            events.append(f"delete_doc:{doc_id}")
            return 1

        def delete_stale_chunks(self, doc_id: str, keep_chunk_ids: list[str]) -> int:
            events.append(f"delete_stale:{doc_id}:{len(keep_chunk_ids)}")
            return 0

        def refresh(self) -> None:
            events.append("refresh")

        def hybrid_search(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

        def count(self) -> int:
            return 0

        def health_check(self) -> dict[str, Any]:
            return {"status": "green"}

    connector = FakeDriveConnector()
    connector.set_file("d1", "doc1.txt", b"initial content one", modified_time="2026-01-01T00:00:00Z", md5_checksum="m1")
    connector.set_file("d2", "doc2.txt", b"initial content two", modified_time="2026-01-01T00:00:00Z", md5_checksum="n1")

    settings = Settings(
        storage_dir=tmp_path / "storage",
        raw_docs_dir=tmp_path / "storage" / "raw_docs",
        state_db_path=tmp_path / "storage" / "sync_state.db",
        faiss_dir=tmp_path / "storage" / "faiss",
        gdrive_folder_id="root-folder",
        embedding_dim=DIM,
        warmup_on_startup=False,
    )
    settings.ensure_directories()
    spy_store = _SpyVectorStore()
    pipeline = RAGPipeline(
        settings=settings,
        connector=connector,
        state_store=SyncStateStore(settings.state_db_path),
        embedder=DeterministicHashEmbedder(),
        vector_store=spy_store,
        llm=StubLLMProvider(),
    )
    try:
        # Initial add sync.
        j1 = pipeline.state_store.create_job(folder_id="root-folder")
        r1 = asyncio.run(pipeline.run_sync_job(job_id=j1.job_id, folder_id="root-folder"))
        assert r1.added_count == 2
        assert events[-1] == "refresh"
        events.clear()

        # Modify both d1 and d2; fail only d2 in bulk upsert.
        connector.set_file("d1", "doc1.txt", b"updated content one", modified_time="2026-01-02T00:00:00Z", md5_checksum="m2")
        connector.set_file("d2", "doc2.txt", b"updated content two", modified_time="2026-01-02T00:00:00Z", md5_checksum="n2")
        spy_store.fail_doc_ids.add("d2")

        j2 = pipeline.state_store.create_job(folder_id="root-folder")
        r2 = asyncio.run(pipeline.run_sync_job(job_id=j2.job_id, folder_id="root-folder"))
        assert r2.updated_count == 1
        assert r2.failed_count == 1
        assert [e["doc_id"] for e in r2.errors] == ["d2"]

        # d1 upserts BEFORE stale delete; d2 never gets stale-deleted; refresh called once at end.
        assert events == ["upsert:d1,d2", "delete_stale:d1:1", "refresh"]
        assert pipeline.state_store.get_document("d1").md5_checksum == "m2"
        assert pipeline.state_store.get_document("d2").md5_checksum == "n1"
    finally:
        pipeline.state_store.close()


def test_oauth_token_persist_readonly_oserror_warns_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: Any,
) -> None:
    connector = GoogleDriveConnector(
        auth_mode="oauth",
        oauth_token_file=str(tmp_path / "ro_creds" / "oauth_token.json"),
    )

    class _FakeCreds:
        def to_json(self) -> str:
            return '{"token": "refreshed"}'

    def _raise_ro(_self: Path, *_args: Any, **_kwargs: Any) -> None:
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(Path, "write_text", _raise_ro)
    with caplog.at_level("WARNING"):
        connector._persist_oauth_token(_FakeCreds())
    assert any("Could not persist refreshed OAuth token" in rec.message for rec in caplog.records)
