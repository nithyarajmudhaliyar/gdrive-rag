"""Question-answering and health API routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Request

from app.api.schemas import AskRequest, AskResponse, HealthResponse
from app.search.rag_pipeline import RAGPipeline

router = APIRouter(tags=["qa"])


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a grounded question over indexed Google Drive documents",
)
async def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Run hybrid retrieval, strict grounding, and versioned caching to answer a question."""
    pipeline = _get_pipeline(request)
    filters = payload.filters.to_domain() if payload.filters else None
    answer = await asyncio.to_thread(
        pipeline.ask,
        payload.query,
        top_k=payload.top_k,
        filters=filters,
    )
    return AskResponse.from_answer(answer)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API, vector store, cache, and model health",
)
async def health(request: Request) -> HealthResponse:
    """Return live service readiness and cache/index metrics."""
    pipeline = _get_pipeline(request)
    report = await asyncio.to_thread(pipeline.health)
    return HealthResponse.model_validate(report)
