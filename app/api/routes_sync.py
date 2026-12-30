"""Sync and document inventory API routes."""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException, Request, status
from fastapi.responses import JSONResponse

from app.api.schemas import (
    DocumentInfo,
    DocumentListResponse,
    SyncDriveRequest,
    SyncQueuedResponse,
    SyncReportResponse,
    SyncStatusResponse,
)
from app.connectors.gdrive import DriveConnectorError
from app.search.rag_pipeline import RAGPipeline

router = APIRouter(tags=["sync"])


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.post(
    "/sync-drive",
    response_model=SyncQueuedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"model": SyncReportResponse, "description": "Sync completed (wait=true)"},
        202: {"model": SyncQueuedResponse, "description": "Sync job enqueued (wait=false)"},
        400: {"description": "Missing GDRIVE_FOLDER_ID or invalid request"},
        503: {"description": "Google Drive credentials missing or unreachable"},
    },
    summary="Trigger an incremental Google Drive sync job (async or wait=true)",
)
async def sync_drive(
    request: Request,
    payload: SyncDriveRequest | None = Body(default=None),
) -> SyncQueuedResponse | JSONResponse:
    """Enqueue a non-blocking Drive sync job (202) or await completion (200)."""
    pipeline = _get_pipeline(request)
    body = payload or SyncDriveRequest()
    try:
        if body.wait:
            job = await pipeline.sync_and_wait(
                folder_id=body.folder_id,
                force_full_sync=body.force_full_sync,
            )
            report = SyncReportResponse.from_record(job)
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=report.model_dump(),
            )
        job = pipeline.start_sync_job(
            folder_id=body.folder_id,
            force_full_sync=body.force_full_sync,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except DriveConnectorError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return SyncQueuedResponse(job_id=job.job_id, status="queued", message="Sync job started")


@router.get(
    "/sync-status/{job_id}",
    response_model=SyncStatusResponse,
    summary="Check live state and counts for a background sync job",
)
async def sync_status(job_id: str, request: Request) -> SyncStatusResponse:
    """Retrieve the persisted state of a sync job by job_id."""
    pipeline = _get_pipeline(request)
    job = pipeline.state_store.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sync job not found: {job_id}",
        )
    return SyncStatusResponse.from_record(job)


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List all synced Google Drive documents",
)
async def list_documents(request: Request) -> DocumentListResponse:
    """Return currently indexed documents from SQLite and the active sync_version."""
    pipeline = _get_pipeline(request)
    docs = pipeline.state_store.list_documents()
    return DocumentListResponse(
        sync_version=pipeline.state_store.get_sync_version(),
        total=len(docs),
        documents=[DocumentInfo.from_record(doc) for doc in docs],
    )
