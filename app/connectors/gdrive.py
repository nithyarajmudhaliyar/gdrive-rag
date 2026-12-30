"""Google Drive API v3 connector supporting Service Account and OAuth 2.0."""

from __future__ import annotations

import io
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from app.connectors.base import (
    DRIVE_FOLDER_MIME,
    GOOGLE_DOC_MIME,
    SUPPORTED_MIME_TYPES,
    DriveFile,
)

logger = logging.getLogger(__name__)

DRIVE_READONLY_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
_RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
_T = TypeVar("_T")


class DriveConnectorError(RuntimeError):
    """Raised when Google Drive authentication or API operations fail."""


class GoogleDriveConnector:
    """Thread-safe Google Drive v3 connector for fetching and exporting documents."""

    def __init__(
        self,
        *,
        auth_mode: Literal["service_account", "oauth"] = "service_account",
        default_folder_id: str = "",
        service_account_file: str = "credentials/service_account.json",
        oauth_client_secrets_file: str = "credentials/oauth_client_secret.json",
        oauth_token_file: str = "credentials/oauth_token.json",
        include_subfolders: bool = True,
        page_size: int = 100,
        max_file_size_bytes: int = 50 * 1024 * 1024,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
        service: Any | None = None,
    ) -> None:
        self.auth_mode = auth_mode
        self.default_folder_id = default_folder_id
        self.service_account_file = service_account_file
        self.oauth_client_secrets_file = oauth_client_secrets_file
        self.oauth_token_file = oauth_token_file
        self.include_subfolders = include_subfolders
        self.page_size = page_size
        self.max_file_size_bytes = max_file_size_bytes
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

        self._injected_service = service
        self._service_lock = threading.Lock()
        self._credentials: Any | None = None
        self._credentials_lock = threading.Lock()
        self._thread_local = threading.local()

    def validate_credentials(self) -> None:
        """Fail fast with DriveConnectorError if required credential files are missing."""
        if self._injected_service is not None:
            return
        if self.auth_mode == "service_account":
            sa_path = Path(self.service_account_file)
            if not sa_path.is_file():
                raise DriveConnectorError(
                    f"Service account credentials file not found: {sa_path}. "
                    "Set GDRIVE_SERVICE_ACCOUNT_FILE or switch GDRIVE_AUTH_MODE=oauth."
                )
            import json

            try:
                data = json.loads(sa_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DriveConnectorError(
                    f"Service account credentials file {sa_path} is unreadable/invalid JSON: {exc}"
                ) from exc
            if not isinstance(data, dict) or not data.get("client_email") or not data.get("private_key"):
                raise DriveConnectorError(
                    f"Service account credentials file {sa_path} is missing required keys "
                    "('client_email', 'private_key')."
                )
        elif self.auth_mode == "oauth":
            token_path = Path(self.oauth_token_file)
            secrets_path = Path(self.oauth_client_secrets_file)
            if not token_path.is_file() and not secrets_path.is_file():
                raise DriveConnectorError(
                    f"OAuth credentials not found ({token_path} or {secrets_path}). "
                    "Provide an OAuth client secret or token JSON, or use GDRIVE_AUTH_MODE=service_account."
                )
        else:
            raise DriveConnectorError(f"Unsupported GDRIVE_AUTH_MODE: {self.auth_mode!r}")

    def _load_credentials(self) -> Any:
        """Load and cache Google API credentials according to auth_mode."""
        with self._credentials_lock:
            if self._credentials is not None:
                if self.auth_mode == "oauth" and getattr(self._credentials, "expired", False):
                    self._refresh_oauth_credentials(self._credentials)
                return self._credentials

            if self.auth_mode == "service_account":
                creds = self._load_service_account_credentials()
            elif self.auth_mode == "oauth":
                creds = self._load_oauth_credentials()
            else:
                raise DriveConnectorError(f"Unsupported GDRIVE_AUTH_MODE: {self.auth_mode!r}")

            self._credentials = creds
            return creds

    def _load_service_account_credentials(self) -> Any:
        sa_path = Path(self.service_account_file)
        if not sa_path.is_file():
            raise DriveConnectorError(
                f"Service account credentials file not found: {sa_path}. "
                "Set GDRIVE_SERVICE_ACCOUNT_FILE or switch GDRIVE_AUTH_MODE=oauth."
            )
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_file(
            str(sa_path),
            scopes=DRIVE_READONLY_SCOPES,
        )

    def _refresh_oauth_credentials(self, creds: Any) -> None:
        from google.auth.transport.requests import Request

        if not getattr(creds, "refresh_token", None):
            raise DriveConnectorError(
                "OAuth token is expired and has no refresh token. Re-authorize interactively."
            )
        creds.refresh(Request())
        self._persist_oauth_token(creds)

    def _persist_oauth_token(self, creds: Any) -> None:
        token_path = Path(self.oauth_token_file)
        try:
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
            try:
                os.chmod(token_path, 0o600)
            except OSError:
                pass
        except OSError as exc:
            logger.warning(
                "Could not persist refreshed OAuth token to %s (%s); "
                "continuing with in-memory credentials.",
                token_path,
                exc,
            )

    def _load_oauth_credentials(self) -> Any:
        from google.oauth2.credentials import Credentials

        token_path = Path(self.oauth_token_file)
        creds: Any | None = None
        if token_path.is_file():
            creds = Credentials.from_authorized_user_file(
                str(token_path),
                scopes=DRIVE_READONLY_SCOPES,
            )

        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            self._refresh_oauth_credentials(creds)
            return creds

        secrets_path = Path(self.oauth_client_secrets_file)
        if not secrets_path.is_file():
            raise DriveConnectorError(
                f"OAuth client secrets file not found: {secrets_path}. "
                "Download an OAuth Desktop client JSON from Google Cloud Console."
            )
        if not sys.stdin.isatty():
            raise DriveConnectorError(
                "Interactive OAuth flow cannot run in a non-interactive environment. "
                f"Generate {token_path} locally first or use GDRIVE_AUTH_MODE=service_account."
            )

        from google_auth_oauthlib.flow import InstalledAppFlow

        flow = InstalledAppFlow.from_client_secrets_file(
            str(secrets_path),
            scopes=DRIVE_READONLY_SCOPES,
        )
        creds = flow.run_local_server(port=0)
        self._persist_oauth_token(creds)
        return creds

    def _get_service(self) -> tuple[Any, threading.Lock | None]:
        """Return a Drive v3 client safe for the calling thread."""
        if self._injected_service is not None:
            return self._injected_service, self._service_lock

        service = getattr(self._thread_local, "service", None)
        if service is None:
            from googleapiclient.discovery import build

            creds = self._load_credentials()
            service = build("drive", "v3", credentials=creds, cache_discovery=False)
            self._thread_local.service = service
        return service, None

    def _execute_with_retry(self, operation_name: str, fn: Callable[[], _T]) -> _T:
        """Retry transient Google Drive HTTP 429/5xx failures with exponential backoff."""
        from googleapiclient.errors import HttpError

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except HttpError as exc:
                status = getattr(getattr(exc, "resp", None), "status", None)
                if status not in _RETRYABLE_HTTP_STATUS or attempt >= self.max_retries:
                    raise DriveConnectorError(
                        f"Google Drive API error during {operation_name} (status={status}): {exc}"
                    ) from exc
                last_exc = exc
                delay = self.retry_base_delay * (2**attempt)
                logger.warning(
                    "Retryable Google Drive error (%s) during %s; retrying in %.2fs (%d/%d)",
                    status,
                    operation_name,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
        raise DriveConnectorError(
            f"Google Drive API failed after retries during {operation_name}: {last_exc}"
        )

    @staticmethod
    def _escape_query_value(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")

    def list_files(self, folder_id: str | None = None) -> list[DriveFile]:
        """List supported non-trashed Drive files in the target folder (and subfolders)."""
        root_folder = (folder_id or self.default_folder_id).strip()
        if not root_folder:
            raise ValueError("GDRIVE_FOLDER_ID is required to list Google Drive files.")

        service, lock = self._get_service()
        queue: deque[str] = deque([root_folder])
        visited_folders: set[str] = set()
        seen_file_ids: set[str] = set()
        results: list[DriveFile] = []

        while queue:
            current_folder = queue.popleft()
            if current_folder in visited_folders:
                continue
            visited_folders.add(current_folder)

            escaped = self._escape_query_value(current_folder)
            query = f"'{escaped}' in parents and trashed = false"
            page_token: str | None = None

            while True:
                def _list_page() -> dict[str, Any]:
                    req = service.files().list(
                        q=query,
                        pageSize=self.page_size,
                        pageToken=page_token,
                        fields=(
                            "nextPageToken, "
                            "files(id, name, mimeType, modifiedTime, md5Checksum, size, webViewLink)"
                        ),
                        supportsAllDrives=True,
                        includeItemsFromAllDrives=True,
                    )
                    if lock is not None:
                        with lock:
                            return req.execute()
                    return req.execute()

                response = self._execute_with_retry(f"list_files({current_folder})", _list_page)
                for item in response.get("files", []):
                    file_id = str(item.get("id", "")).strip()
                    mime_type = str(item.get("mimeType", "")).strip()
                    if not file_id:
                        continue

                    if mime_type == DRIVE_FOLDER_MIME:
                        if self.include_subfolders and file_id not in visited_folders:
                            queue.append(file_id)
                        continue

                    if mime_type not in SUPPORTED_MIME_TYPES:
                        logger.debug(
                            "Skipping unsupported Drive file %s (%s)",
                            item.get("name"),
                            mime_type,
                        )
                        continue

                    if file_id in seen_file_ids:
                        continue
                    seen_file_ids.add(file_id)

                    raw_size = item.get("size")
                    size_bytes: int | None = None
                    if raw_size is not None:
                        try:
                            size_bytes = int(raw_size)
                        except (TypeError, ValueError):
                            size_bytes = None

                    if size_bytes is not None and size_bytes > self.max_file_size_bytes:
                        logger.warning(
                            "Skipping oversized Drive file %s (%d bytes > limit %d bytes)",
                            item.get("name"),
                            size_bytes,
                            self.max_file_size_bytes,
                        )
                        continue

                    results.append(
                        DriveFile(
                            doc_id=file_id,
                            file_name=str(item.get("name") or file_id),
                            mime_type=mime_type,
                            modified_time=str(item.get("modifiedTime") or ""),
                            md5_checksum=item.get("md5Checksum"),
                            size_bytes=size_bytes,
                            web_view_link=item.get("webViewLink"),
                            source="gdrive",
                        )
                    )

                page_token = response.get("nextPageToken")
                if not page_token:
                    break

        results.sort(key=lambda f: (f.file_name.lower(), f.doc_id))
        logger.info(
            "Discovered %d supported files across %d Drive folder(s)",
            len(results),
            len(visited_folders),
        )
        return results

    def download_file(self, drive_file: DriveFile) -> bytes:
        """Download binary file contents or export a Google Doc as plain text."""
        if drive_file.mime_type not in SUPPORTED_MIME_TYPES:
            raise DriveConnectorError(
                f"Unsupported MIME type for download: {drive_file.mime_type}"
            )

        service, lock = self._get_service()

        def _download() -> bytes:
            from googleapiclient.http import MediaIoBaseDownload

            if drive_file.mime_type == GOOGLE_DOC_MIME:
                request = service.files().export_media(
                    fileId=drive_file.doc_id,
                    mimeType="text/plain",
                )
            else:
                request = service.files().get_media(
                    fileId=drive_file.doc_id,
                    supportsAllDrives=True,
                )

            buffer = io.BytesIO()
            downloader = MediaIoBaseDownload(buffer, request)
            done = False
            while not done:
                if lock is not None:
                    with lock:
                        _, done = downloader.next_chunk()
                else:
                    _, done = downloader.next_chunk()
                if buffer.tell() > self.max_file_size_bytes:
                    raise DriveConnectorError(
                        f"File {drive_file.file_name!r} exceeded maximum size limit "
                        f"({self.max_file_size_bytes} bytes)"
                    )
            return buffer.getvalue()

        return self._execute_with_retry(f"download_file({drive_file.doc_id})", _download)
