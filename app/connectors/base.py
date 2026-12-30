"""Base connector protocol and DriveFile metadata dataclass."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT_PLAIN_MIME = "text/plain"

SUPPORTED_MIME_TYPES: frozenset[str] = frozenset(
    {
        PDF_MIME,
        GOOGLE_DOC_MIME,
        DOCX_MIME,
        TEXT_PLAIN_MIME,
    }
)

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """Convert an arbitrary document filename into a safe local filename component."""
    cleaned = name.replace("\\", "_").replace("/", "_").replace("\x00", "")
    cleaned = _UNSAFE_FILENAME_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._ ")
    if not cleaned:
        return "document"
    if len(cleaned) <= max_length:
        return cleaned
    if "." in cleaned:
        stem, ext = cleaned.rsplit(".", 1)
        if 1 <= len(ext) <= 10:
            allowed_stem = max(1, max_length - len(ext) - 1)
            return f"{stem[:allowed_stem]}.{ext}"
    return cleaned[:max_length]


@dataclass(frozen=True, slots=True)
class DriveFile:
    """Metadata describing a remote file retrieved from a document connector."""

    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    md5_checksum: str | None = None
    size_bytes: int | None = None
    web_view_link: str | None = None
    source: str = "gdrive"

    def local_mirror_name(self) -> str:
        """Build the sanitized filename for storing a raw local copy."""
        safe_name = sanitize_filename(self.file_name)
        if self.mime_type == GOOGLE_DOC_MIME and not safe_name.lower().endswith(".txt"):
            safe_name = f"{safe_name}.txt"
        return f"{sanitize_filename(self.doc_id)}_{safe_name}"


@runtime_checkable
class BaseConnector(Protocol):
    """Protocol implemented by Google Drive (and mock) connectors."""

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        """List supported non-trashed files inside the target folder."""
        ...

    def download_file(self, drive_file: DriveFile) -> bytes:
        """Download or export the raw bytes of a Drive file."""
        ...
