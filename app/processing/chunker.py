"""Structure-aware recursive chunker with word-aligned overlap and metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from app.processing.parsers import ParsedPage

DEFAULT_SEPARATORS: tuple[str, ...] = (
    "\n## ",
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    "; ",
    " ",
)

_PREFIX_SEPARATORS = frozenset({"\n## "})
_SUFFIX_SEPARATORS = frozenset({". ", "? ", "! ", "; "})


@dataclass(frozen=True, slots=True)
class Chunk:
    """Single text chunk with full provenance metadata for retrieval and citations."""

    chunk_id: str
    chunk_text: str
    doc_id: str
    file_name: str
    source: str
    mime_type: str
    modified_time: str
    page: int
    chunk_index: int
    web_view_link: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        """Return metadata payload stored alongside vectors."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_text": self.chunk_text,
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "source": self.source,
            "mime_type": self.mime_type,
            "modified_time": self.modified_time,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "web_view_link": self.web_view_link,
        }


def embedding_text(chunk: Chunk) -> str:
    """Build embedding input with lightweight document context prefix."""
    return f"Document: {chunk.file_name}\n{chunk.chunk_text}"


def _split_preserving_separator(text: str, separator: str) -> list[str]:
    """Split text on separator while keeping heading prefixes and sentence punctuation."""
    parts = text.split(separator)
    if len(parts) <= 1:
        return [text]

    pieces: list[str] = []
    if separator in _PREFIX_SEPARATORS:
        if parts[0].strip():
            pieces.append(parts[0])
        for part in parts[1:]:
            if part:
                pieces.append(f"## {part}")
    elif separator in _SUFFIX_SEPARATORS:
        last_idx = len(parts) - 1
        punct = separator.rstrip(" ")
        for idx, part in enumerate(parts):
            if not part:
                continue
            pieces.append(f"{part}{punct}" if idx < last_idx else part)
    else:
        pieces = [part for part in parts if part]

    return pieces


def _join_separator_for(separator: str) -> str:
    """Return the connector string used when re-merging units split by separator."""
    if separator in _PREFIX_SEPARATORS:
        return "\n\n"
    if separator in _SUFFIX_SEPARATORS:
        return " "
    return separator


def _word_aligned_overlap_tail(text: str, overlap: int) -> str:
    """Extract up to `overlap` trailing characters starting cleanly on a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()

    tail = text[-overlap:]
    # If the cut lands inside a word, advance past the partial leading word.
    prev_char = text[-overlap - 1]
    if not prev_char.isspace() and not tail[0].isspace():
        ws_pos = next((i for i, ch in enumerate(tail) if ch.isspace()), -1)
        if ws_pos != -1:
            tail = tail[ws_pos + 1 :]
        else:
            # Single word exceeds overlap window; skip overlap to avoid broken fragments.
            return ""
    return tail.strip()


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Fallback slice splitter when a single token exceeds chunk_size."""
    chunks: list[str] = []
    step = max(1, chunk_size - chunk_overlap)
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start += step
    return chunks


def _merge_pieces(
    pieces: list[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
    joiner: str,
) -> list[str]:
    """Greedily pack ordered pieces into chunks up to chunk_size with word-aligned overlap."""
    chunks: list[str] = []
    current = ""

    for raw_piece in pieces:
        piece = raw_piece.strip()
        if not piece:
            continue

        if not current:
            current = piece
            continue

        candidate = f"{current}{joiner}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        chunks.append(current)
        overlap_tail = _word_aligned_overlap_tail(current, chunk_overlap)
        if overlap_tail and len(overlap_tail) + len(joiner) + len(piece) <= chunk_size:
            current = f"{overlap_tail}{joiner}{piece}"
        else:
            # Keep forward progress cleanly even when `piece` nearly fills `chunk_size`.
            if overlap_tail and overlap_tail != piece:
                sep = " " if not overlap_tail.endswith("\n") else ""
                combined = f"{overlap_tail}{sep}{piece}"
                current = combined if len(combined) <= chunk_size else piece
            else:
                current = piece

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _recursive_break(
    text: str,
    separators: Sequence[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Recursively decompose text until every unit fits within chunk_size."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]
    if not separators:
        return _hard_split(stripped, chunk_size, chunk_overlap)

    separator = separators[0]
    remaining = separators[1:]

    if separator not in stripped:
        return _recursive_break(stripped, remaining, chunk_size, chunk_overlap)

    raw_pieces = _split_preserving_separator(stripped, separator)
    if len(raw_pieces) <= 1:
        return _recursive_break(stripped, remaining, chunk_size, chunk_overlap)

    bounded_pieces: list[str] = []
    for piece in raw_pieces:
        clean_piece = piece.strip()
        if not clean_piece:
            continue
        if len(clean_piece) <= chunk_size:
            bounded_pieces.append(clean_piece)
        else:
            bounded_pieces.extend(
                _recursive_break(clean_piece, remaining, chunk_size, chunk_overlap)
            )

    return _merge_pieces(
        bounded_pieces,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        joiner=_join_separator_for(separator),
    )


def recursive_split(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split text recursively using priority separators and word-aligned overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    return _recursive_break(text, separators, chunk_size, chunk_overlap)


def chunk_pages(
    pages: Sequence[ParsedPage],
    *,
    doc_id: str,
    file_name: str,
    mime_type: str,
    modified_time: str,
    source: str = "gdrive",
    web_view_link: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[Chunk]:
    """Chunk cleaned pages and attach consistent metadata to every Chunk."""
    chunks: list[Chunk] = []
    global_index = 0

    for page_obj in pages:
        page_chunks = recursive_split(
            page_obj.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
        )
        for text in page_chunks:
            chunk_id = f"{doc_id}::p{page_obj.page}::c{global_index}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    chunk_text=text,
                    doc_id=doc_id,
                    file_name=file_name,
                    source=source,
                    mime_type=mime_type,
                    modified_time=modified_time,
                    page=page_obj.page,
                    chunk_index=global_index,
                    web_view_link=web_view_link,
                )
            )
            global_index += 1

    return chunks
