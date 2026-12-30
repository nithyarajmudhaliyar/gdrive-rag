"""Application configuration loaded from environment variables and .env files."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for the Google Drive RAG Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Google Drive RAG Engine"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    warmup_on_startup: bool = True
    preload_embedder_on_startup: bool = False

    # Local storage paths
    storage_dir: Path = Path("storage")
    raw_docs_dir: Path = Path("storage/raw_docs")
    state_db_path: Path = Path("storage/sync_state.db")
    faiss_dir: Path = Path("storage/faiss")

    # Google Drive connector
    gdrive_auth_mode: Literal["service_account", "oauth"] = "service_account"
    gdrive_folder_id: str = ""
    gdrive_service_account_file: str = "credentials/service_account.json"
    gdrive_oauth_client_secrets_file: str = "credentials/oauth_client_secret.json"
    gdrive_oauth_token_file: str = "credentials/oauth_token.json"
    gdrive_include_subfolders: bool = True
    gdrive_page_size: int = Field(default=100, ge=1, le=1000)

    # Document processing & chunking
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=120, ge=0, le=2000)
    max_file_size_mb: int = Field(default=50, ge=1, le=500)
    header_footer_min_pages: int = Field(default=3, ge=2)
    header_footer_repeat_ratio: float = Field(default=0.6, ge=0.3, le=1.0)

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    query_embedding_cache_size: int = Field(default=512, ge=0)

    # Vector store selection & OpenSearch settings
    vector_store: Literal["opensearch", "faiss"] = "faiss"
    opensearch_url: str | None = None
    opensearch_host: str = "localhost"
    opensearch_port: int = Field(default=9200, ge=1, le=65535)
    opensearch_use_ssl: bool = False
    opensearch_verify_certs: bool = False
    opensearch_username: str | None = None
    opensearch_password: str | None = None
    opensearch_index_name: str = "gdrive_rag_chunks"
    opensearch_timeout: int = Field(default=30, ge=1, le=300)

    # Hybrid retrieval & grounding
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidate_k: int = Field(default=24, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)
    similarity_threshold: float = Field(default=0.42, ge=-1.0, le=1.0)
    max_context_chars: int = Field(default=12000, ge=500, le=100000)

    # Sync-versioned answer cache
    answer_cache_max_size: int = Field(default=256, ge=0)
    answer_cache_ttl_seconds: int = Field(default=3600, ge=1)

    # Async ingestion pipeline
    sync_max_concurrency: int = Field(default=4, ge=1, le=32)
    sync_bulk_batch_size: int = Field(default=100, ge=1, le=1000)

    # LLM answer layer
    llm_provider: Literal["gemini", "openai", "stub"] = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_retry_base_delay: float = Field(default=1.0, ge=0.0, le=30.0)
    llm_timeout_seconds: int = Field(default=30, ge=1, le=300)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return ["*"]
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return ["*"]

    @model_validator(mode="after")
    def _validate_and_normalize(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size")
        if self.opensearch_url:
            parsed = urlparse(self.opensearch_url)
            if parsed.hostname:
                self.opensearch_host = parsed.hostname
            if parsed.port:
                self.opensearch_port = parsed.port
            if parsed.scheme == "https":
                self.opensearch_use_ssl = True
            elif parsed.scheme == "http":
                self.opensearch_use_ssl = False
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.raw_docs_dir.mkdir(parents=True, exist_ok=True)
        self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.faiss_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
