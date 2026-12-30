"""FastAPI application entrypoint with lifespan warmup, CORS, and error handling."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes_ask import router as ask_router
from app.api.routes_sync import router as sync_router
from app.config import Settings, get_settings
from app.connectors.gdrive import DriveConnectorError
from app.processing.parsers import DocumentParseError, UnsupportedMimeTypeError
from app.search.rag_pipeline import RAGPipeline, build_pipeline

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


def create_app(
    *,
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application (supports DI for testing)."""
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_pipeline = pipeline or build_pipeline(resolved_settings)
        app.state.settings = resolved_settings
        app.state.pipeline = active_pipeline

        if resolved_settings.warmup_on_startup:
            try:
                await asyncio.to_thread(active_pipeline.vector_store.ensure_index)
            except Exception as exc:
                logger.warning("Vector store warmup deferred: %s", exc)

            if resolved_settings.preload_embedder_on_startup:
                warmup_fn = getattr(active_pipeline.embedder, "warmup", None)
                if callable(warmup_fn):
                    try:
                        await asyncio.to_thread(warmup_fn)
                    except Exception as exc:
                        logger.warning("Embedder warmup deferred: %s", exc)

        logger.info(
            "Started %s (vector_store=%s, llm_provider=%s, llm_model=%s)",
            resolved_settings.app_name,
            resolved_settings.vector_store,
            active_pipeline.llm.provider_name,
            active_pipeline.llm.model_id,
        )
        try:
            yield
        finally:
            await active_pipeline.wait_for_background_jobs()
            active_pipeline.state_store.close()
            logger.info("Shut down %s cleanly", resolved_settings.app_name)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Production-clean Google Drive RAG Platform with incremental sync, "
            "hybrid BM25 + k-NN retrieval (OpenSearch/FAISS), metadata filtering, "
            "versioned TTL/LRU caching, and strict grounding."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=resolved_settings.cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(UnsupportedMimeTypeError)
    async def _unsupported_mime_handler(
        _request: Request, exc: UnsupportedMimeTypeError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.exception_handler(DocumentParseError)
    async def _parse_error_handler(
        _request: Request, exc: DocumentParseError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": str(exc)},
        )

    @app.exception_handler(DriveConnectorError)
    async def _drive_error_handler(
        _request: Request, exc: DriveConnectorError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @app.exception_handler(ValueError)
    async def _value_error_handler(
        _request: Request, exc: ValueError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc)},
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    app.include_router(sync_router)
    app.include_router(ask_router)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def _root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/ui", status_code=status.HTTP_307_TEMPORARY_REDIRECT)

    @app.get("/ui", include_in_schema=False)
    async def _serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    return app


app = create_app()
