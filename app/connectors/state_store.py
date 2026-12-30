"""SQLite state store tracking synced Drive files, sync_version, and job history."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Persisted sync state for a single indexed Google Drive document."""

    doc_id: str
    file_name: str
    mime_type: str
    source: str
    modified_time: str
    md5_checksum: str | None
    content_hash: str | None
    raw_path: str | None
    web_view_link: str | None
    chunk_count: int
    synced_at: str


@dataclass(slots=True)
class SyncJobRecord:
    """Persisted status and statistics for a background sync job."""

    job_id: str
    status: str
    folder_id: str | None
    force_full_sync: bool
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    total_files: int = 0
    added_count: int = 0
    updated_count: int = 0
    skipped_count: int = 0
    deleted_count: int = 0
    failed_count: int = 0
    chunks_indexed: int = 0
    sync_version_before: int | None = None
    sync_version_after: int | None = None
    duration_ms: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)


class SyncStateStore:
    """Thread-safe SQLite store for incremental Drive sync and cache versioning."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'gdrive',
                    modified_time TEXT NOT NULL,
                    md5_checksum TEXT,
                    content_hash TEXT,
                    raw_path TEXT,
                    web_view_link TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    synced_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO metadata (key, value) VALUES ('sync_version', '0')
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    folder_id TEXT,
                    force_full_sync INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    total_files INTEGER NOT NULL DEFAULT 0,
                    added_count INTEGER NOT NULL DEFAULT 0,
                    updated_count INTEGER NOT NULL DEFAULT 0,
                    skipped_count INTEGER NOT NULL DEFAULT 0,
                    deleted_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    chunks_indexed INTEGER NOT NULL DEFAULT 0,
                    sync_version_before INTEGER,
                    sync_version_after INTEGER,
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    errors_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            # Lightweight migration for pre-existing sync_state.db files.
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(sync_jobs)").fetchall()
            }
            if "duration_ms" not in cols:
                self._conn.execute(
                    "ALTER TABLE sync_jobs ADD COLUMN duration_ms REAL NOT NULL DEFAULT 0.0"
                )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def get_sync_version(self) -> int:
        """Return the current monotonically increasing sync version."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM metadata WHERE key = 'sync_version'"
            ).fetchone()
            return int(row["value"]) if row else 0

    def increment_sync_version(self) -> int:
        """Atomically increment and return sync_version after index mutations."""
        with self._lock:
            current = self.get_sync_version()
            new_version = current + 1
            self._conn.execute(
                """
                INSERT INTO metadata (key, value) VALUES ('sync_version', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(new_version),),
            )
            self._conn.commit()
            return new_version

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            doc_id=row["doc_id"],
            file_name=row["file_name"],
            mime_type=row["mime_type"],
            source=row["source"],
            modified_time=row["modified_time"],
            md5_checksum=row["md5_checksum"],
            content_hash=row["content_hash"],
            raw_path=row["raw_path"],
            web_view_link=row["web_view_link"],
            chunk_count=int(row["chunk_count"]),
            synced_at=row["synced_at"],
        )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        """Fetch a single document record by doc_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        """Return all tracked documents ordered by filename."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY LOWER(file_name), doc_id"
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def get_documents_map(self) -> dict[str, DocumentRecord]:
        """Return all tracked documents keyed by doc_id."""
        return {doc.doc_id: doc for doc in self.list_documents()}

    def upsert_document(self, record: DocumentRecord) -> None:
        """Insert or update a document's sync state."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_name, mime_type, source, modified_time,
                    md5_checksum, content_hash, raw_path, web_view_link,
                    chunk_count, synced_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    file_name = excluded.file_name,
                    mime_type = excluded.mime_type,
                    source = excluded.source,
                    modified_time = excluded.modified_time,
                    md5_checksum = excluded.md5_checksum,
                    content_hash = excluded.content_hash,
                    raw_path = excluded.raw_path,
                    web_view_link = excluded.web_view_link,
                    chunk_count = excluded.chunk_count,
                    synced_at = excluded.synced_at
                """,
                (
                    record.doc_id,
                    record.file_name,
                    record.mime_type,
                    record.source,
                    record.modified_time,
                    record.md5_checksum,
                    record.content_hash,
                    record.raw_path,
                    record.web_view_link,
                    record.chunk_count,
                    record.synced_at,
                ),
            )
            self._conn.commit()

    def delete_document(self, doc_id: str) -> None:
        """Delete a document record from sync state."""
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> SyncJobRecord:
        try:
            errors = json.loads(row["errors_json"]) if row["errors_json"] else []
        except json.JSONDecodeError:
            errors = []
        return SyncJobRecord(
            job_id=row["job_id"],
            status=row["status"],
            folder_id=row["folder_id"],
            force_full_sync=bool(row["force_full_sync"]),
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            total_files=int(row["total_files"]),
            added_count=int(row["added_count"]),
            updated_count=int(row["updated_count"]),
            skipped_count=int(row["skipped_count"]),
            deleted_count=int(row["deleted_count"]),
            failed_count=int(row["failed_count"]),
            chunks_indexed=int(row["chunks_indexed"]),
            sync_version_before=row["sync_version_before"],
            sync_version_after=row["sync_version_after"],
            duration_ms=float(row["duration_ms"] or 0.0),
            errors=errors,
        )

    def create_job(
        self,
        *,
        folder_id: str | None,
        force_full_sync: bool = False,
        job_id: str | None = None,
    ) -> SyncJobRecord:
        """Persist a new queued sync job and return its record."""
        created_at = utc_now_iso()
        resolved_id = job_id or uuid.uuid4().hex
        sync_version = self.get_sync_version()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sync_jobs (
                    job_id, status, folder_id, force_full_sync,
                    created_at, sync_version_before, errors_json
                ) VALUES (?, 'queued', ?, ?, ?, ?, '[]')
                """,
                (resolved_id, folder_id, int(force_full_sync), created_at, sync_version),
            )
            self._conn.commit()
        return SyncJobRecord(
            job_id=resolved_id,
            status="queued",
            folder_id=folder_id,
            force_full_sync=force_full_sync,
            created_at=created_at,
            sync_version_before=sync_version,
        )

    def update_job(self, job_id: str, **fields: Any) -> SyncJobRecord:
        """Update selected fields on an existing sync job."""
        allowed = {
            "status",
            "started_at",
            "finished_at",
            "total_files",
            "added_count",
            "updated_count",
            "skipped_count",
            "deleted_count",
            "failed_count",
            "chunks_indexed",
            "sync_version_before",
            "sync_version_after",
            "duration_ms",
            "errors",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"Unsupported sync job field: {key!r}")
            if key == "errors":
                assignments.append("errors_json = ?")
                values.append(json.dumps(value))
            else:
                assignments.append(f"{key} = ?")
                values.append(value)

        if not assignments:
            job = self.get_job(job_id)
            if job is None:
                raise KeyError(f"Sync job not found: {job_id}")
            return job

        values.append(job_id)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE sync_jobs SET {', '.join(assignments)} WHERE job_id = ?",
                values,
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                raise KeyError(f"Sync job not found: {job_id}")
            row = self._conn.execute(
                "SELECT * FROM sync_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_job(row)

    def get_job(self, job_id: str) -> SyncJobRecord | None:
        """Retrieve a sync job by job_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sync_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[SyncJobRecord]:
        """Return recent sync jobs ordered newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sync_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_job(row) for row in rows]
