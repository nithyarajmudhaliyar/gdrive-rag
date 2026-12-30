"""Async ingestion orchestrator and grounded RAG Q&A pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.connectors.base import BaseConnector, DriveFile
from app.connectors.gdrive import GoogleDriveConnector
from app.connectors.state_store import DocumentRecord, SyncJobRecord, SyncStateStore, utc_now_iso
from app.embedding.base import BaseEmbedder
from app.embedding.sentence_transformer import SentenceTransformerEmbedder
from app.processing.chunker import Chunk, chunk_pages, embedding_text
from app.processing.cleaner import clean_pages
from app.processing.parsers import parse_document
from app.search.base import BaseVectorStore, MetadataFilter, SearchHit
from app.search.cache import VersionedTTLLRUCache, make_answer_cache_key
from app.search.faiss_store import FaissVectorStore
from app.search.llm import REFUSAL_MESSAGE, BaseLLM, build_llm_provider
from app.search.opensearch_store import OpenSearchVectorStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ProcessedDocument:
    drive_file: DriveFile
    is_update: bool
    raw_path: str | None
    content_hash: str
    chunks: list[Chunk]
    embeddings: np.ndarray


@dataclass(frozen=True, slots=True)
class RAGCitation:
    """Verified chunk-level citation attached to an answer."""

    doc_id: str
    file_name: str
    chunk_index: int
    page: int
    score: float
    excerpt: str


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    """Structured answer returned by RAGPipeline.ask()."""

    answer: str
    sources: list[str]
    citations: list[RAGCitation]
    cached: bool


def _needs_reindex(
    remote: DriveFile,
    local: DocumentRecord | None,
    *,
    force_full_sync: bool,
) -> bool:
    """Determine whether a remote Drive file must be fetched and (re-)indexed."""
    if force_full_sync or local is None:
        return True
    if remote.modified_time != local.modified_time:
        return True
    if remote.mime_type != local.mime_type:
        return True
    if remote.file_name != local.file_name:
        return True
    if remote.md5_checksum is not None and remote.md5_checksum != local.md5_checksum:
        return True
    return False


def _save_raw_mirror(raw_docs_dir: Path, drive_file: DriveFile, content: bytes) -> Path:
    """Save a local raw copy of a downloaded/exported Drive file."""
    raw_docs_dir.mkdir(parents=True, exist_ok=True)
    target = (raw_docs_dir / drive_file.local_mirror_name()).resolve()
    root = raw_docs_dir.resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe raw mirror path derived for {drive_file.doc_id!r}")
    target.write_bytes(content)
    return target


def _safe_remove_mirror(raw_docs_dir: Path, raw_path: str | None) -> None:
    """Delete a local raw mirror file if it exists inside raw_docs_dir."""
    if not raw_path:
        return
    try:
        candidate = Path(raw_path).resolve()
        root = raw_docs_dir.resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            candidate.unlink()
    except OSError as exc:
        logger.warning("Could not delete raw mirror file %s: %s", raw_path, exc)


def _truncate_excerpt(text: str, max_chars: int = 320) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars)
    if cutoff <= max_chars // 2:
        cutoff = max_chars
    return f"{collapsed[:cutoff].rstrip()}..."


def _hit_to_citation(hit: SearchHit) -> RAGCitation:
    return RAGCitation(
        doc_id=hit.doc_id,
        file_name=hit.file_name,
        chunk_index=hit.chunk_index,
        page=hit.page,
        score=round(hit.dense_score, 4),
        excerpt=_truncate_excerpt(hit.chunk_text),
    )


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


class RAGPipeline:
    """Coordinates async incremental Drive sync and grounded hybrid RAG queries."""

    def __init__(
        self,
        *,
        settings: Settings,
        connector: BaseConnector,
        state_store: SyncStateStore,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        llm: BaseLLM,
        answer_cache: VersionedTTLLRUCache | None = None,
    ) -> None:
        self.settings = settings
        self.connector = connector
        self.state_store = state_store
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm
        self.answer_cache = answer_cache or VersionedTTLLRUCache(
            max_size=settings.answer_cache_max_size,
            ttl_seconds=settings.answer_cache_ttl_seconds,
            initial_version=state_store.get_sync_version(),
        )
        self._sync_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[SyncJobRecord]] = set()

    def validate_sync_request(self, folder_id: str | None = None) -> str:
        """Validate folder_id and Drive connector credentials before starting a sync."""
        resolved_folder = (folder_id or self.settings.gdrive_folder_id).strip()
        if not resolved_folder:
            raise ValueError(
                "folder_id is required (pass it in the request body or set GDRIVE_FOLDER_ID)."
            )
        validator = getattr(self.connector, "validate_credentials", None)
        if callable(validator):
            validator()
        return resolved_folder

    def _parse_clean_chunk(self, drive_file: DriveFile, content: bytes) -> list[Chunk]:
        pages = parse_document(
            content,
            mime_type=drive_file.mime_type,
            file_name=drive_file.file_name,
        )
        cleaned_pages = clean_pages(
            pages,
            min_pages=self.settings.header_footer_min_pages,
            repeat_ratio=self.settings.header_footer_repeat_ratio,
        )
        return chunk_pages(
            cleaned_pages,
            doc_id=drive_file.doc_id,
            file_name=drive_file.file_name,
            mime_type=drive_file.mime_type,
            modified_time=drive_file.modified_time,
            source=drive_file.source,
            web_view_link=drive_file.web_view_link,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    def _process_file_sync(
        self,
        drive_file: DriveFile,
        *,
        is_update: bool,
    ) -> _ProcessedDocument:
        """Download, mirror, parse, clean, chunk, and embed a single file (thread-pool work)."""
        content = self.connector.download_file(drive_file)
        if len(content) > self.settings.max_file_size_bytes:
            raise ValueError(
                f"File {drive_file.file_name!r} exceeds max size "
                f"({len(content)} > {self.settings.max_file_size_bytes} bytes)"
            )
        raw_path = _save_raw_mirror(self.settings.raw_docs_dir, drive_file, content)
        content_hash = hashlib.md5(content).hexdigest()
        chunks = self._parse_clean_chunk(drive_file, content)
        if chunks:
            embed_inputs = [embedding_text(chunk) for chunk in chunks]
            embeddings = self.embedder.embed_documents(embed_inputs)
        else:
            embeddings = np.empty((0, self.embedder.dimension), dtype=np.float32)

        return _ProcessedDocument(
            drive_file=drive_file,
            is_update=is_update,
            raw_path=str(raw_path),
            content_hash=content_hash,
            chunks=chunks,
            embeddings=embeddings,
        )

    def start_sync_job(
        self,
        *,
        folder_id: str | None = None,
        force_full_sync: bool = False,
    ) -> SyncJobRecord:
        """Enqueue a non-blocking background Drive sync job and return its queued status."""
        resolved_folder = self.validate_sync_request(folder_id)
        job = self.state_store.create_job(
            folder_id=resolved_folder,
            force_full_sync=force_full_sync,
        )
        task = asyncio.create_task(
            self.run_sync_job(
                job_id=job.job_id,
                folder_id=resolved_folder,
                force_full_sync=force_full_sync,
            ),
            name=f"gdrive-sync-{job.job_id[:8]}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return job

    async def sync_and_wait(
        self,
        *,
        folder_id: str | None = None,
        force_full_sync: bool = False,
    ) -> SyncJobRecord:
        """Create a sync job, await completion under the sync lock, and return the report."""
        resolved_folder = self.validate_sync_request(folder_id)
        job = self.state_store.create_job(
            folder_id=resolved_folder,
            force_full_sync=force_full_sync,
        )
        return await self.run_sync_job(
            job_id=job.job_id,
            folder_id=resolved_folder,
            force_full_sync=force_full_sync,
        )

    async def wait_for_background_jobs(self) -> None:
        """Await all currently tracked background sync tasks (useful on shutdown/tests)."""
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)

    async def run_sync_job(
        self,
        *,
        job_id: str,
        folder_id: str,
        force_full_sync: bool = False,
    ) -> SyncJobRecord:
        """Execute incremental Drive sync with bounded concurrency and bulk indexing."""
        async with self._sync_lock:
            run_started = time.perf_counter()
            sync_version_before = self.state_store.get_sync_version()
            self.state_store.update_job(
                job_id,
                status="running",
                started_at=utc_now_iso(),
                sync_version_before=sync_version_before,
            )

            errors: list[dict[str, str]] = []
            added_count = 0
            updated_count = 0
            skipped_count = 0
            deleted_count = 0
            failed_count = 0
            chunks_indexed = 0

            try:
                await asyncio.to_thread(self.vector_store.ensure_index)
                remote_files = await asyncio.to_thread(self.connector.list_files, folder_id)
                local_map = self.state_store.get_documents_map()

                remote_by_id: dict[str, DriveFile] = {f.doc_id: f for f in remote_files}
                to_process: list[tuple[DriveFile, bool]] = []
                for remote in remote_files:
                    local = local_map.get(remote.doc_id)
                    if _needs_reindex(remote, local, force_full_sync=force_full_sync):
                        to_process.append((remote, local is not None))
                    else:
                        skipped_count += 1

                to_delete_ids = [
                    doc_id for doc_id in local_map if doc_id not in remote_by_id
                ]

                self.state_store.update_job(
                    job_id,
                    total_files=len(remote_files),
                    skipped_count=skipped_count,
                )

                semaphore = asyncio.Semaphore(self.settings.sync_max_concurrency)

                async def _bounded_process(
                    drive_file: DriveFile, is_update: bool
                ) -> _ProcessedDocument | None:
                    nonlocal failed_count
                    async with semaphore:
                        try:
                            return await asyncio.to_thread(
                                self._process_file_sync,
                                drive_file,
                                is_update=is_update,
                            )
                        except Exception as exc:
                            failed_count += 1
                            logger.exception(
                                "Failed processing Drive file %s (%s)",
                                drive_file.file_name,
                                drive_file.doc_id,
                            )
                            errors.append(
                                {
                                    "doc_id": drive_file.doc_id,
                                    "file_name": drive_file.file_name,
                                    "stage": "process",
                                    "error": str(exc),
                                }
                            )
                            return None

                processed_results = await asyncio.gather(
                    *[_bounded_process(df, is_upd) for df, is_upd in to_process]
                )
                ready_docs = [doc for doc in processed_results if doc is not None]

                # Bulk-upsert all new chunks BEFORE deleting stale chunks for updated docs
                # so transient upsert failures never cause data loss on existing indexed docs.
                batch_size = self.settings.sync_bulk_batch_size
                all_chunks: list[Chunk] = []
                all_vectors: list[np.ndarray] = []
                for doc in ready_docs:
                    if doc.chunks:
                        all_chunks.extend(doc.chunks)
                        all_vectors.append(doc.embeddings)

                failed_doc_ids: set[str] = set()
                if all_chunks:
                    combined_matrix = np.vstack(all_vectors).astype(np.float32, copy=False)
                    for start in range(0, len(all_chunks), batch_size):
                        end = min(len(all_chunks), start + batch_size)
                        batch_chunks = all_chunks[start:end]
                        batch_embs = combined_matrix[start:end]
                        try:
                            bulk_result = await asyncio.to_thread(
                                self.vector_store.upsert_chunks,
                                batch_chunks,
                                batch_embs,
                            )
                            chunks_indexed += bulk_result.indexed_count
                            for d_id, err_msg in sorted(bulk_result.failed_doc_errors.items()):
                                if d_id not in failed_doc_ids:
                                    failed_doc_ids.add(d_id)
                                    failed_count += 1
                                    doc_name = (
                                        remote_by_id[d_id].file_name
                                        if d_id in remote_by_id
                                        else d_id
                                    )
                                    errors.append(
                                        {
                                            "doc_id": d_id,
                                            "file_name": doc_name,
                                            "stage": "bulk_upsert",
                                            "error": err_msg,
                                        }
                                    )
                        except Exception as exc:
                            batch_doc_ids = {chunk.doc_id for chunk in batch_chunks}
                            logger.exception("Bulk upsert batch failed for docs %s", batch_doc_ids)
                            for d_id in sorted(batch_doc_ids):
                                if d_id not in failed_doc_ids:
                                    failed_doc_ids.add(d_id)
                                    failed_count += 1
                                    errors.append(
                                        {
                                            "doc_id": d_id,
                                            "file_name": remote_by_id[d_id].file_name,
                                            "stage": "bulk_upsert",
                                            "error": str(exc),
                                        }
                                    )

                # For updated docs whose upsert succeeded, prune only stale chunks not in the
                # newly indexed ID set, then persist SQLite document state.
                synced_at = utc_now_iso()
                for doc in ready_docs:
                    df = doc.drive_file
                    if df.doc_id in failed_doc_ids:
                        continue
                    if doc.is_update:
                        keep_ids = [chunk.chunk_id for chunk in doc.chunks]
                        try:
                            await asyncio.to_thread(
                                self.vector_store.delete_stale_chunks,
                                df.doc_id,
                                keep_ids,
                            )
                        except Exception as exc:
                            failed_count += 1
                            errors.append(
                                {
                                    "doc_id": df.doc_id,
                                    "file_name": df.file_name,
                                    "stage": "delete_stale_chunks",
                                    "error": str(exc),
                                }
                            )
                            continue
                    self.state_store.upsert_document(
                        DocumentRecord(
                            doc_id=df.doc_id,
                            file_name=df.file_name,
                            mime_type=df.mime_type,
                            source=df.source,
                            modified_time=df.modified_time,
                            md5_checksum=df.md5_checksum,
                            content_hash=doc.content_hash,
                            raw_path=doc.raw_path,
                            web_view_link=df.web_view_link,
                            chunk_count=len(doc.chunks),
                            synced_at=synced_at,
                        )
                    )
                    if doc.is_update:
                        updated_count += 1
                    else:
                        added_count += 1

                # Prune documents deleted from Google Drive.
                for doc_id in to_delete_ids:
                    local_rec = local_map[doc_id]
                    try:
                        await asyncio.to_thread(self.vector_store.delete_by_doc_id, doc_id)
                        _safe_remove_mirror(self.settings.raw_docs_dir, local_rec.raw_path)
                        self.state_store.delete_document(doc_id)
                        deleted_count += 1
                    except Exception as exc:
                        failed_count += 1
                        logger.exception("Failed pruning deleted doc %s", doc_id)
                        errors.append(
                            {
                                "doc_id": doc_id,
                                "file_name": local_rec.file_name,
                                "stage": "prune_deleted",
                                "error": str(exc),
                            }
                        )

                mutated = (added_count + updated_count + deleted_count) > 0
                if mutated or chunks_indexed > 0:
                    await asyncio.to_thread(self.vector_store.refresh)
                if mutated:
                    sync_version_after = self.state_store.increment_sync_version()
                    self.answer_cache.set_version(sync_version_after)
                else:
                    sync_version_after = sync_version_before

                duration_ms = round((time.perf_counter() - run_started) * 1000.0, 2)
                return self.state_store.update_job(
                    job_id,
                    status="completed",
                    finished_at=utc_now_iso(),
                    total_files=len(remote_files),
                    added_count=added_count,
                    updated_count=updated_count,
                    skipped_count=skipped_count,
                    deleted_count=deleted_count,
                    failed_count=failed_count,
                    chunks_indexed=chunks_indexed,
                    sync_version_after=sync_version_after,
                    duration_ms=duration_ms,
                    errors=errors,
                )
            except Exception as exc:
                logger.exception("Sync job %s failed", job_id)
                errors.append({"doc_id": "", "file_name": "", "stage": "sync", "error": str(exc)})
                duration_ms = round((time.perf_counter() - run_started) * 1000.0, 2)
                return self.state_store.update_job(
                    job_id,
                    status="failed",
                    finished_at=utc_now_iso(),
                    added_count=added_count,
                    updated_count=updated_count,
                    skipped_count=skipped_count,
                    deleted_count=deleted_count,
                    failed_count=failed_count + 1,
                    chunks_indexed=chunks_indexed,
                    sync_version_after=self.state_store.get_sync_version(),
                    duration_ms=duration_ms,
                    errors=errors,
                )

    def ask(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
    ) -> RAGAnswer:
        """Answer a query using hybrid search, strict grounding, and versioned caching."""
        resolved_top_k = top_k or self.settings.retrieval_top_k
        sync_version = self.state_store.get_sync_version()
        self.answer_cache.set_version(sync_version)

        cache_key = make_answer_cache_key(
            query=query,
            top_k=resolved_top_k,
            filters=filters,
            sync_version=sync_version,
            model_id=self.llm.model_id,
        )
        cached_entry: RAGAnswer | None = self.answer_cache.get(cache_key, sync_version)
        if cached_entry is not None:
            return RAGAnswer(
                answer=cached_entry.answer,
                sources=cached_entry.sources,
                citations=cached_entry.citations,
                cached=True,
            )

        query_embedding = self.embedder.embed_query(query)
        candidate_k = max(self.settings.retrieval_candidate_k, resolved_top_k * 4)
        hits = self.vector_store.hybrid_search(
            query,
            query_embedding,
            top_k=resolved_top_k,
            candidate_k=candidate_k,
            filters=filters,
        )

        # Pre-LLM strict grounding / refusal gate.
        max_dense = max((hit.dense_score for hit in hits), default=-1.0)
        if not hits or max_dense < self.settings.similarity_threshold:
            refusal = RAGAnswer(
                answer=REFUSAL_MESSAGE,
                sources=[],
                citations=[],
                cached=False,
            )
            self.answer_cache.set(cache_key, refusal, sync_version)
            return refusal

        llm_response = self.llm.generate_grounded_answer(query, hits)

        # Deterministic post-validation against retrieved chunks.
        if not llm_response.answered_from_context:
            refusal = RAGAnswer(
                answer=llm_response.answer.strip() or REFUSAL_MESSAGE,
                sources=[],
                citations=[],
                cached=False,
            )
            self.answer_cache.set(cache_key, refusal, sync_version)
            return refusal

        retrieved_file_names = {hit.file_name for hit in hits}
        cited_raw = [name.strip() for name in llm_response.cited_files if name.strip()]
        valid_cited = {name for name in cited_raw if name in retrieved_file_names}

        if cited_raw and not valid_cited:
            # Every citation claimed by the LLM was absent from retrieved context -> refuse.
            refusal = RAGAnswer(
                answer=REFUSAL_MESSAGE,
                sources=[],
                citations=[],
                cached=False,
            )
            self.answer_cache.set(cache_key, refusal, sync_version)
            return refusal

        selected_hits = (
            [hit for hit in hits if hit.file_name in valid_cited]
            if valid_cited
            else hits
        )
        # Preserve relevance ordering while deduplicating sources.
        sources = _dedupe_preserve_order([hit.file_name for hit in selected_hits])
        citations = [_hit_to_citation(hit) for hit in selected_hits]

        result = RAGAnswer(
            answer=llm_response.answer.strip() or REFUSAL_MESSAGE,
            sources=sources,
            citations=citations,
            cached=False,
        )
        self.answer_cache.set(cache_key, result, sync_version)
        return result

    def health(self) -> dict[str, Any]:
        """Return compact service health matching GET /health contract."""
        store_health = self.vector_store.health_check()
        docs = self.state_store.list_documents()
        overall = "ok" if store_health.get("status") in {"green", "yellow"} else "degraded"
        return {
            "status": overall,
            "vector_store": self.settings.vector_store,
            "documents_indexed": len(docs),
            "sync_version": self.state_store.get_sync_version(),
        }


def build_vector_store(settings: Settings) -> BaseVectorStore:
    """Create the configured vector store implementation (opensearch or faiss)."""
    if settings.vector_store == "opensearch":
        return OpenSearchVectorStore(
            host=settings.opensearch_host,
            port=settings.opensearch_port,
            index_name=settings.opensearch_index_name,
            dimension=settings.embedding_dim,
            use_ssl=settings.opensearch_use_ssl,
            verify_certs=settings.opensearch_verify_certs,
            username=settings.opensearch_username,
            password=settings.opensearch_password,
            timeout=settings.opensearch_timeout,
            rrf_k=settings.rrf_k,
        )
    if settings.vector_store == "faiss":
        return FaissVectorStore(
            index_dir=settings.faiss_dir,
            dimension=settings.embedding_dim,
            rrf_k=settings.rrf_k,
        )
    raise ValueError(f"Unsupported VECTOR_STORE: {settings.vector_store!r}")


def build_pipeline(settings: Settings) -> RAGPipeline:
    """Construct a complete RAGPipeline wired from runtime Settings."""
    settings.ensure_directories()
    state_store = SyncStateStore(settings.state_db_path)
    connector = GoogleDriveConnector(
        auth_mode=settings.gdrive_auth_mode,
        default_folder_id=settings.gdrive_folder_id,
        service_account_file=settings.gdrive_service_account_file,
        oauth_client_secrets_file=settings.gdrive_oauth_client_secrets_file,
        oauth_token_file=settings.gdrive_oauth_token_file,
        include_subfolders=settings.gdrive_include_subfolders,
        page_size=settings.gdrive_page_size,
        max_file_size_bytes=settings.max_file_size_bytes,
    )
    embedder = SentenceTransformerEmbedder(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
        batch_size=settings.embedding_batch_size,
        query_instruction=settings.embedding_query_instruction,
        query_cache_size=settings.query_embedding_cache_size,
    )
    vector_store = build_vector_store(settings)
    llm = build_llm_provider(settings)
    cache = VersionedTTLLRUCache(
        max_size=settings.answer_cache_max_size,
        ttl_seconds=settings.answer_cache_ttl_seconds,
        initial_version=state_store.get_sync_version(),
    )
    return RAGPipeline(
        settings=settings,
        connector=connector,
        state_store=state_store,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        answer_cache=cache,
    )
