"""Document extraction, text cleaning, and structure-aware recursive chunking."""

from .chunker import Chunk, DEFAULT_SEPARATORS, chunk_pages, embedding_text, recursive_split
from .cleaner import clean_pages, clean_text, strip_repeated_headers_footers
from .parsers import DocumentParseError, ParsedPage, UnsupportedMimeTypeError, parse_document

__all__ = [
    "Chunk",
    "DEFAULT_SEPARATORS",
    "DocumentParseError",
    "ParsedPage",
    "UnsupportedMimeTypeError",
    "chunk_pages",
    "clean_pages",
    "clean_text",
    "embedding_text",
    "parse_document",
    "recursive_split",
    "strip_repeated_headers_footers",
]
