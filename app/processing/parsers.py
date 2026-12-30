"""Format-specific document extractors for PDF, DOCX, Google Docs, and TXT."""

from __future__ import annotations

import io
from dataclasses import dataclass

from app.connectors.base import (
    DOCX_MIME,
    GOOGLE_DOC_MIME,
    PDF_MIME,
    TEXT_PLAIN_MIME,
)


class UnsupportedMimeTypeError(ValueError):
    """Raised when attempting to parse a MIME type without a registered parser."""


class DocumentParseError(ValueError):
    """Raised when document bytes are corrupted or unreadable."""


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Extracted text corresponding to a single 1-indexed document page."""

    page: int
    text: str


def _decode_text_bytes(content: bytes) -> str:
    """Decode plain-text bytes with UTF-8 BOM handling and safe fallbacks."""
    if not content:
        return ""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _parse_pdf(content: bytes, file_name: str) -> list[ParsedPage]:
    """Extract PDF text page-by-page using PyMuPDF."""
    import pymupdf

    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            pages: list[ParsedPage] = []
            for idx, page in enumerate(doc, start=1):
                pages.append(ParsedPage(page=idx, text=page.get_text("text") or ""))
            return pages
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse PDF {file_name!r}: {exc}") from exc


def _paragraph_has_page_break(paragraph_element) -> bool:
    """Return True if an XML paragraph element contains an explicit Word page break."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for br in paragraph_element.iter(f"{w_ns}br"):
        if br.get(f"{w_ns}type") == "page":
            return True
    return False


def _format_docx_paragraph(paragraph) -> str:
    """Format a DOCX paragraph, preserving heading levels as Markdown markers."""
    text = (paragraph.text or "").strip()
    if not text:
        return ""
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    lower_style = style_name.lower()
    if lower_style.startswith("heading"):
        suffix = lower_style.replace("heading", "").strip()
        try:
            level = max(1, min(6, int(suffix)))
        except ValueError:
            level = 2
        # Normalize headings to `## ` at level >= 2 so the chunker recognizes section boundaries.
        prefix = "#" * level
        return f"{prefix} {text}"
    return text


def _format_docx_table(table) -> str:
    """Serialize a DOCX table into readable pipe-delimited rows."""
    rows: list[str] = []
    for row in table.rows:
        cells = [" ".join((cell.text or "").split()) for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _parse_docx(content: bytes, file_name: str) -> list[ParsedPage]:
    """Extract DOCX paragraphs and tables in body order using python-docx."""
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError(f"Failed to parse DOCX {file_name!r}: {exc}") from exc

    pages: list[ParsedPage] = []
    current_blocks: list[str] = []
    current_page = 1

    def _flush_page() -> None:
        nonlocal current_blocks
        pages.append(ParsedPage(page=current_page, text="\n\n".join(current_blocks)))
        current_blocks = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            formatted = _format_docx_paragraph(para)
            if formatted:
                current_blocks.append(formatted)
            if _paragraph_has_page_break(child):
                _flush_page()
                current_page += 1
        elif isinstance(child, CT_Tbl):
            table_text = _format_docx_table(Table(child, doc))
            if table_text:
                current_blocks.append(table_text)

    if current_blocks or not pages:
        _flush_page()

    return pages


def _parse_plain_text(content: bytes) -> list[ParsedPage]:
    """Decode plain-text or exported Google Docs bytes, honoring form-feed page breaks."""
    text = _decode_text_bytes(content)
    if "\f" in text:
        return [
            ParsedPage(page=idx, text=segment)
            for idx, segment in enumerate(text.split("\f"), start=1)
        ]
    return [ParsedPage(page=1, text=text)]


def parse_document(
    content: bytes,
    mime_type: str,
    file_name: str = "",
) -> list[ParsedPage]:
    """Dispatch document bytes to the appropriate parser by MIME type."""
    if mime_type == PDF_MIME:
        return _parse_pdf(content, file_name)
    if mime_type == DOCX_MIME:
        return _parse_docx(content, file_name)
    if mime_type in (GOOGLE_DOC_MIME, TEXT_PLAIN_MIME):
        return _parse_plain_text(content)
    raise UnsupportedMimeTypeError(
        f"Unsupported MIME type {mime_type!r} for file {file_name!r}"
    )
