"""Text normalization, PDF de-hyphenation, and repeated header/footer stripping."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from app.processing.parsers import ParsedPage

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DEHYPHENATE_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_INLINE_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINES_RE = re.compile(r"\n{3,}")
_DIGITS_RE = re.compile(r"\d+")
_STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\-\s*\d+\s*\-|\d+)$",
    re.IGNORECASE,
)


def _normalize_unicode_and_lines(text: str) -> str:
    """Apply Unicode NFKC normalization and standardize line endings/control chars."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    return normalized


def _canonical_edge_line(line: str) -> str:
    """Normalize digits and whitespace so running headers like 'Page 1 of 5' match."""
    collapsed = _INLINE_SPACES_RE.sub(" ", line.strip()).lower()
    return _DIGITS_RE.sub("#", collapsed)


def _is_candidate_edge_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and len(stripped) <= 140


def strip_repeated_headers_footers(
    pages: list[ParsedPage],
    *,
    min_pages: int = 3,
    repeat_ratio: float = 0.6,
) -> list[ParsedPage]:
    """Remove repeated running headers, footers, and standalone edge page numbers."""
    if len(pages) < min_pages:
        return pages

    threshold = max(2, math.ceil(len(pages) * repeat_ratio))
    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()
    split_pages: list[list[str]] = [p.text.splitlines() for p in pages]

    for lines in split_pages:
        non_empty = [idx for idx, line in enumerate(lines) if line.strip()]
        if not non_empty:
            continue
        top = lines[non_empty[0]]
        if _is_candidate_edge_line(top):
            header_counts[_canonical_edge_line(top)] += 1
        if len(non_empty) > 1:
            bottom = lines[non_empty[-1]]
            if _is_candidate_edge_line(bottom):
                footer_counts[_canonical_edge_line(bottom)] += 1

    repeated_headers = {line for line, count in header_counts.items() if count >= threshold}
    repeated_footers = {line for line, count in footer_counts.items() if count >= threshold}

    cleaned_pages: list[ParsedPage] = []
    for page_obj, lines in zip(pages, split_pages):
        mutable = list(lines)

        # Remove top running header (or standalone page number)
        for idx, line in enumerate(mutable):
            if not line.strip():
                continue
            canonical = _canonical_edge_line(line)
            if canonical in repeated_headers or _STANDALONE_PAGE_NUM_RE.match(line.strip()):
                mutable[idx] = ""
            break

        # Remove bottom running footer (or standalone page number)
        for idx in range(len(mutable) - 1, -1, -1):
            line = mutable[idx]
            if not line.strip():
                continue
            canonical = _canonical_edge_line(line)
            if canonical in repeated_footers or _STANDALONE_PAGE_NUM_RE.match(line.strip()):
                mutable[idx] = ""
            break

        cleaned_pages.append(ParsedPage(page=page_obj.page, text="\n".join(mutable)))

    return cleaned_pages


def clean_text(text: str) -> str:
    """Normalize Unicode, de-hyphenate PDF line wraps, and collapse noisy whitespace."""
    if not text:
        return ""
    cleaned = _normalize_unicode_and_lines(text)
    cleaned = _DEHYPHENATE_RE.sub(r"\1\2", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        collapsed = _INLINE_SPACES_RE.sub(" ", raw_line).strip()
        lines.append(collapsed)

    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_pages(
    pages: list[ParsedPage],
    *,
    min_pages: int = 3,
    repeat_ratio: float = 0.6,
) -> list[ParsedPage]:
    """Normalize pages, strip repeated running headers/footers, and drop blank pages."""
    if not pages:
        return []
    normalized = [
        ParsedPage(page=page.page, text=_normalize_unicode_and_lines(page.text))
        for page in pages
    ]
    without_edges = strip_repeated_headers_footers(
        normalized,
        min_pages=min_pages,
        repeat_ratio=repeat_ratio,
    )
    results: list[ParsedPage] = []
    for page in without_edges:
        cleaned = clean_text(page.text)
        if cleaned:
            results.append(ParsedPage(page=page.page, text=cleaned))
    return results
