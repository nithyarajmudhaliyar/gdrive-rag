"""Grounded LLM answer providers with structured JSON output and retries."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Callable, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, Field

from app.search.base import SearchHit

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "I couldn't find relevant information in the synced Google Drive documents."
)

SYSTEM_PROMPT = f"""You are a strict, closed-book document Q&A assistant over a user's Google Drive files.

Rules:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT excerpts.
2. Do NOT use outside knowledge, speculation, or unstated assumptions.
3. If the CONTEXT does not contain enough information to answer the question accurately, set "answered_from_context" to false, set "cited_files" to [], and set "answer" to: "{REFUSAL_MESSAGE}"
4. When you answer from CONTEXT, keep the answer clear, concise, and faithful to the excerpts, and list ONLY exact file_name strings from the provided CONTEXT headers in "cited_files".
5. Respond with valid JSON matching the schema:
   {{"answer": string, "answered_from_context": boolean, "cited_files": string[]}}
"""

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
        "how", "why", "can", "could", "should", "would", "does", "did", "about", "into",
        "our", "your", "their", "they", "you", "all", "any", "per", "may", "will",
    }
)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_T = TypeVar("_T")


class LLMResponse(BaseModel):
    """Structured JSON answer contract enforced across all LLM providers."""

    answer: str
    answered_from_context: bool
    cited_files: list[str] = Field(default_factory=list)


@runtime_checkable
class BaseLLM(Protocol):
    """Protocol implemented by grounded answer generation providers."""

    @property
    def provider_name(self) -> str:
        ...

    @property
    def model_id(self) -> str:
        ...

    def generate_grounded_answer(self, query: str, hits: list[SearchHit]) -> LLMResponse:
        """Generate a structured, strictly grounded answer from retrieved chunks."""
        ...


def build_user_prompt(
    query: str,
    hits: list[SearchHit],
    *,
    max_context_chars: int = 12000,
) -> str:
    """Format retrieved chunks into a bounded closed-book prompt."""
    sections: list[str] = []
    used_chars = 0
    for idx, hit in enumerate(hits, start=1):
        header = (
            f"[{idx}] File: {hit.file_name} | Page: {hit.page} | "
            f"Chunk: {hit.chunk_index} | Doc ID: {hit.doc_id}"
        )
        block = f"{header}\n{hit.chunk_text.strip()}"
        if sections and used_chars + len(block) + 2 > max_context_chars:
            break
        if not sections and len(block) > max_context_chars:
            block = block[:max_context_chars]
        sections.append(block)
        used_chars += len(block) + 2

    context_text = "\n\n".join(sections) if sections else "(No context available)"
    return (
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION:\n{query.strip()}\n\n"
        "Return only the JSON object."
    )


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        status = getattr(resp, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _is_retryable_error(exc: BaseException) -> bool:
    code = _extract_status_code(exc)
    if code in _RETRYABLE_STATUS_CODES:
        return True
    name = type(exc).__name__.lower()
    if any(token in name for token in ("ratelimit", "timeout", "connection", "unavailable")):
        return True
    message = str(exc).lower()
    return any(token in message for token in ("429", "503", "resource exhausted", "unavailable"))


def _call_with_retry(
    fn: Callable[[], _T],
    *,
    max_retries: int,
    base_delay: float,
    operation_name: str,
) -> _T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt >= max_retries:
                raise
            last_exc = exc
            jitter = random.uniform(0.0, 0.25 * base_delay) if base_delay > 0 else 0.0
            delay = (base_delay * (2**attempt)) + jitter
            logger.warning(
                "Retryable LLM error during %s (%s); retrying in %.2fs (%d/%d)",
                operation_name,
                exc,
                delay,
                attempt + 1,
                max_retries,
            )
            if delay > 0:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class GeminiLLMProvider:
    """Google Gemini structured-output provider using the google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        max_context_chars: int = 12000,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.max_context_chars = max_context_chars
        self._client = client

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_id(self) -> str:
        return self._model

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ValueError(
                "GEMINI_API_KEY is required when LLM_PROVIDER=gemini. "
                "Set it in .env or switch LLM_PROVIDER=openai|stub."
            )
        from google import genai

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate_grounded_answer(self, query: str, hits: list[SearchHit]) -> LLMResponse:
        if not hits:
            return LLMResponse(
                answer=REFUSAL_MESSAGE,
                answered_from_context=False,
                cited_files=[],
            )

        from google.genai import types

        client = self._get_client()
        prompt = build_user_prompt(query, hits, max_context_chars=self.max_context_chars)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=LLMResponse,
        )

        def _invoke() -> LLMResponse:
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, LLMResponse):
                return parsed
            if isinstance(parsed, dict):
                return LLMResponse.model_validate(parsed)
            raw_text = getattr(response, "text", None) or ""
            return LLMResponse.model_validate_json(_strip_json_fences(raw_text))

        return _call_with_retry(
            _invoke,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            operation_name=f"gemini:{self._model}",
        )


class OpenAILLMProvider:
    """Optional OpenAI structured-output provider using the openai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        max_context_chars: int = 12000,
        timeout_seconds: int = 30,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.max_context_chars = max_context_chars
        self.timeout_seconds = timeout_seconds
        self._client = client

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_id(self) -> str:
        return self._model

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai. "
                "Set it in .env or switch LLM_PROVIDER=gemini|stub."
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=self._api_key, timeout=self.timeout_seconds)
        return self._client

    def generate_grounded_answer(self, query: str, hits: list[SearchHit]) -> LLMResponse:
        if not hits:
            return LLMResponse(
                answer=REFUSAL_MESSAGE,
                answered_from_context=False,
                cited_files=[],
            )

        client = self._get_client()
        prompt = build_user_prompt(query, hits, max_context_chars=self.max_context_chars)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        def _invoke() -> LLMResponse:
            completion = client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                temperature=self.temperature,
                response_format=LLMResponse,
            )
            message = completion.choices[0].message
            parsed = getattr(message, "parsed", None)
            if isinstance(parsed, LLMResponse):
                return parsed
            content = getattr(message, "content", None) or ""
            return LLMResponse.model_validate_json(_strip_json_fences(content))

        return _call_with_retry(
            _invoke,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
            operation_name=f"openai:{self._model}",
        )


class StubLLMProvider:
    """Deterministic offline LLM provider for unit/E2E tests and dry runs."""

    def __init__(
        self,
        *,
        handler: Callable[[str, list[SearchHit]], LLMResponse] | None = None,
        model_name: str = "stub-grounded-v1",
    ) -> None:
        self._handler = handler
        self._model = model_name
        self.call_count = 0

    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def model_id(self) -> str:
        return self._model

    @staticmethod
    def _content_terms(text: str) -> set[str]:
        return {
            tok for tok in _WORD_RE.findall(text.lower()) if len(tok) > 2 and tok not in _STOPWORDS
        }

    def generate_grounded_answer(self, query: str, hits: list[SearchHit]) -> LLMResponse:
        self.call_count += 1
        if self._handler is not None:
            return self._handler(query, hits)

        if not hits:
            return LLMResponse(
                answer=REFUSAL_MESSAGE,
                answered_from_context=False,
                cited_files=[],
            )

        query_terms = self._content_terms(query)
        scored_hits: list[tuple[int, SearchHit]] = []
        for hit in hits:
            overlap = len(query_terms & self._content_terms(hit.chunk_text))
            if overlap > 0 or not query_terms:
                scored_hits.append((overlap, hit))

        if not scored_hits:
            return LLMResponse(
                answer=REFUSAL_MESSAGE,
                answered_from_context=False,
                cited_files=[],
            )

        scored_hits.sort(key=lambda pair: (-pair[0], -pair[1].score))
        selected = [hit for _, hit in scored_hits[:2]]
        excerpts = [" ".join(hit.chunk_text.split())[:800] for hit in selected]
        cited_files: list[str] = []
        for hit in selected:
            if hit.file_name not in cited_files:
                cited_files.append(hit.file_name)

        answer = f"Based on the retrieved documents: {' '.join(excerpts)}"
        return LLMResponse(
            answer=answer,
            answered_from_context=True,
            cited_files=cited_files,
        )


def build_llm_provider(settings: Any) -> BaseLLM:
    """Instantiate the configured LLM provider from application Settings."""
    provider = settings.llm_provider
    if provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
            retry_base_delay=settings.llm_retry_base_delay,
            max_context_chars=settings.max_context_chars,
        )
    if provider == "openai":
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            temperature=settings.llm_temperature,
            max_retries=settings.llm_max_retries,
            retry_base_delay=settings.llm_retry_base_delay,
            max_context_chars=settings.max_context_chars,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if provider == "stub":
        return StubLLMProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider!r}")
