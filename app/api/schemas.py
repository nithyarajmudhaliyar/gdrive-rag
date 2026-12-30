"""Pydantic v2 request and response schemas matching the exact API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.connectors.state_store import DocumentRecord, SyncJobRecord
from app.search.base import MetadataFilter
from app.search.rag_pipeline import RAGAnswer, RAGCitation

FilterField = str | list[str] | None


class MetadataFilterSchema(BaseModel):
    """Optional exact-match metadata filters (string or list of strings per field)."""

    model_config = ConfigDict(extra="forbid")

    file_name: FilterField = Field(
        default=None,
        description="Exact file name or list of file names (e.g. ['refund_policy.pdf'])",
    )
    doc_id: FilterField = Field(
        default=None,
        description="Exact Google Drive document ID or list of IDs",
    )
    mime_type: FilterField = Field(
        default=None,
        description="Exact MIME type or list of MIME types",
    )
    source: FilterField = Field(
        default=None,
        description="Exact source identifier or list (e.g. 'gdrive')",
    )

    def to_domain(self) -> MetadataFilter | None:
        filt = MetadataFilter(
            file_name=self.file_name,
            doc_id=self.doc_id,
            mime_type=self.mime_type,
            source=self.source,
        )
        return None if filt.is_empty() else filt


class SyncDriveRequest(BaseModel):
    """Optional request payload for triggering a Google Drive sync."""

    model_config = ConfigDict(extra="forbid")

    folder_id: str | None = Field(
        default=None,
        description="Override GDRIVE_FOLDER_ID for this sync job",
    )
    force_full_sync: bool = Field(
        default=False,
        description="Re-download and re-index all remote files even if unchanged",
    )
    wait: bool = Field(
        default=False,
        description="When true, wait for sync completion and return HTTP 200 with the full report",
    )


class SyncQueuedResponse(BaseModel):
    """HTTP 202 response returned when POST /sync-drive runs asynchronously (wait=false)."""

    job_id: str
    status: Literal["queued"] = "queued"
    message: str = "Sync job started"


class SyncJobError(BaseModel):
    doc_id: str
    file_name: str
    stage: str
    error: str


class SyncReportResponse(BaseModel):
    """Full sync report returned by POST /sync-drive (wait=true)."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    added: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks_indexed: int = 0
    sync_version: int = 0
    errors: list[SyncJobError] = Field(default_factory=list)
    duration_ms: float = 0.0

    @classmethod
    def from_record(cls, record: SyncJobRecord) -> SyncReportResponse:
        sync_version = (
            record.sync_version_after
            if record.sync_version_after is not None
            else (record.sync_version_before or 0)
        )
        return cls(
            job_id=record.job_id,
            status=record.status,  # type: ignore[arg-type]
            added=record.added_count,
            updated=record.updated_count,
            skipped=record.skipped_count,
            deleted=record.deleted_count,
            chunks_indexed=record.chunks_indexed,
            sync_version=sync_version,
            errors=[SyncJobError.model_validate(err) for err in record.errors],
            duration_ms=record.duration_ms,
        )


class SyncStatusResponse(SyncReportResponse):
    """Live job state and metadata returned by GET /sync-status/{job_id}."""

    folder_id: str | None = None
    force_full_sync: bool = False
    total_files: int = 0
    failed: int = 0
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None

    @classmethod
    def from_record(cls, record: SyncJobRecord) -> SyncStatusResponse:
        sync_version = (
            record.sync_version_after
            if record.sync_version_after is not None
            else (record.sync_version_before or 0)
        )
        return cls(
            job_id=record.job_id,
            status=record.status,  # type: ignore[arg-type]
            added=record.added_count,
            updated=record.updated_count,
            skipped=record.skipped_count,
            deleted=record.deleted_count,
            failed=record.failed_count,
            chunks_indexed=record.chunks_indexed,
            sync_version=sync_version,
            errors=[SyncJobError.model_validate(err) for err in record.errors],
            duration_ms=record.duration_ms,
            folder_id=record.folder_id,
            force_full_sync=record.force_full_sync,
            total_files=record.total_files,
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
        )


class DocumentInfo(BaseModel):
    """Metadata summary for a synced Google Drive document."""

    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    chunk_count: int
    synced_at: str
    source: str = "gdrive"
    md5_checksum: str | None = None
    web_view_link: str | None = None

    @classmethod
    def from_record(cls, record: DocumentRecord) -> DocumentInfo:
        return cls(
            doc_id=record.doc_id,
            file_name=record.file_name,
            mime_type=record.mime_type,
            modified_time=record.modified_time,
            chunk_count=record.chunk_count,
            synced_at=record.synced_at,
            source=record.source,
            md5_checksum=record.md5_checksum,
            web_view_link=record.web_view_link,
        )


class DocumentListResponse(BaseModel):
    """List of all currently indexed documents and active sync_version."""

    sync_version: int
    total: int
    documents: list[DocumentInfo]


class AskRequest(BaseModel):
    """Request payload for grounded Q&A over synced Google Drive documents."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000, description="User query")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for number of retrieved chunks",
    )
    filters: MetadataFilterSchema | None = Field(
        default=None,
        description="Optional exact-match metadata filters",
    )

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


class CitationItem(BaseModel):
    """Verified chunk-level citation pointing back to a retrieved Google Drive chunk."""

    doc_id: str
    file_name: str
    chunk_index: int
    page: int
    score: float
    excerpt: str

    @classmethod
    def from_citation(cls, cit: RAGCitation) -> CitationItem:
        return cls(
            doc_id=cit.doc_id,
            file_name=cit.file_name,
            chunk_index=cit.chunk_index,
            page=cit.page,
            score=cit.score,
            excerpt=cit.excerpt,
        )


class AskResponse(BaseModel):
    """Grounded Q&A answer response with deduplicated sources and chunk citations."""

    answer: str
    sources: list[str]
    citations: list[CitationItem]
    cached: bool

    @classmethod
    def from_answer(cls, ans: RAGAnswer) -> AskResponse:
        return cls(
            answer=ans.answer,
            sources=ans.sources,
            citations=[CitationItem.from_citation(c) for c in ans.citations],
            cached=ans.cached,
        )


class HealthResponse(BaseModel):
    """Compact readiness snapshot returned by GET /health."""

    status: Literal["ok", "degraded"]
    vector_store: str
    documents_indexed: int
    sync_version: int
