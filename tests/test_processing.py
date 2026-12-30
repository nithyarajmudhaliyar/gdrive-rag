"""Tests for PDF/DOCX/TXT extraction, text cleaning, and recursive chunking."""

from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document

from app.connectors.base import DOCX_MIME, GOOGLE_DOC_MIME, PDF_MIME, TEXT_PLAIN_MIME
from app.processing.chunker import chunk_pages, embedding_text, recursive_split
from app.processing.cleaner import clean_pages, clean_text
from app.processing.parsers import (
    DocumentParseError,
    ParsedPage,
    UnsupportedMimeTypeError,
    parse_document,
)


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        return doc.tobytes()
    finally:
        doc.close()


def _make_docx_bytes() -> bytes:
    doc = Document()
    doc.add_heading("Refund Overview", level=2)
    doc.add_paragraph("Customers receive a full refund within 30 calendar days.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Payment Method"
    table.cell(0, 1).text = "SLA"
    table.cell(1, 0).text = "Credit Card"
    table.cell(1, 1).text = "5-7 business days"
    doc.add_page_break()
    doc.add_heading("Exceptions", level=2)
    doc.add_paragraph("Domain renewals are non-refundable.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_pdf_page_by_page_and_strip_running_headers_footers() -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "ACME CONFIDENTIAL\nBody content on page one about billing.\nPage 1 of 4",
            "ACME CONFIDENTIAL\nBody content on page two about refunds.\nPage 2 of 4",
            "ACME CONFIDENTIAL\nBody content on page three about audits.\nPage 3 of 4",
            "ACME CONFIDENTIAL\nBody content on page four about SLAs.\nPage 4 of 4",
        ]
    )
    pages = parse_document(pdf_bytes, PDF_MIME, "policy.pdf")
    assert [p.page for p in pages] == [1, 2, 3, 4]
    assert "page one" in pages[0].text
    assert "page four" in pages[3].text

    cleaned = clean_pages(pages, min_pages=3, repeat_ratio=0.6)
    assert len(cleaned) == 4
    for page in cleaned:
        assert "ACME CONFIDENTIAL" not in page.text
        assert "Page " not in page.text
    assert "billing" in cleaned[0].text
    assert "SLAs" in cleaned[3].text


def test_parse_docx_extracts_headings_tables_and_page_breaks() -> None:
    docx_bytes = _make_docx_bytes()
    pages = parse_document(docx_bytes, DOCX_MIME, "refund.docx")
    assert len(pages) == 2
    assert "## Refund Overview" in pages[0].text
    assert "Payment Method | SLA" in pages[0].text
    assert "Credit Card | 5-7 business days" in pages[0].text
    assert "## Exceptions" in pages[1].text
    assert "non-refundable" in pages[1].text


def test_parse_plain_text_and_google_doc_encodings() -> None:
    bom_bytes = "\ufeffHello World\fSecond Page".encode("utf-8")
    pages = parse_document(bom_bytes, TEXT_PLAIN_MIME, "notes.txt")
    assert [p.page for p in pages] == [1, 2]
    assert pages[0].text == "Hello World"
    assert pages[1].text == "Second Page"

    cp1252_bytes = "Café policy — updated".encode("cp1252")
    gdoc_pages = parse_document(cp1252_bytes, GOOGLE_DOC_MIME, "Policy Doc")
    assert len(gdoc_pages) == 1
    assert "Café policy — updated" in gdoc_pages[0].text


def test_parse_errors() -> None:
    with pytest.raises(UnsupportedMimeTypeError):
        parse_document(b"data", "image/png", "photo.png")
    with pytest.raises(DocumentParseError):
        parse_document(b"not a real pdf", PDF_MIME, "broken.pdf")


def test_clean_text_normalizes_unicode_dehyphenates_and_collapses_whitespace() -> None:
    raw = "ﬁnancial  subscrip-\ntions   and\t\tpolicies.\r\n\r\n\r\n\r\nSelf-\nAssessment stays."
    cleaned = clean_text(raw)
    assert "financial subscriptions and policies." in cleaned
    assert "\n\n\n" not in cleaned
    assert "Self-\nAssessment" in cleaned


def test_recursive_chunker_overlap_boundaries_and_metadata() -> None:
    section_a = "## Alpha Section\n" + " ".join(
        [f"Alpha sentence number {i} explains refund eligibility rules." for i in range(14)]
    )
    section_b = "## Beta Section\n" + " ".join(
        [f"Beta sentence number {i} explains security compliance SLAs." for i in range(14)]
    )
    text = f"{section_a}\n\n{section_b}"

    pieces = recursive_split(text, chunk_size=320, chunk_overlap=60)
    assert len(pieces) >= 4
    assert all(len(piece) <= 320 for piece in pieces)
    assert any(piece.startswith("## Beta Section") for piece in pieces)

    # Verify word-aligned overlap between adjacent chunks within the same section.
    alpha_chunks = [p for p in pieces if "Alpha sentence" in p]
    assert len(alpha_chunks) >= 2
    first_words = alpha_chunks[0].split()
    second_words = alpha_chunks[1].split()
    assert first_words[-1] in second_words[:15]

    pages = [
        ParsedPage(page=1, text=section_a),
        ParsedPage(page=2, text=section_b),
    ]
    chunks = chunk_pages(
        pages,
        doc_id="doc-1",
        file_name="handbook.pdf",
        mime_type=PDF_MIME,
        modified_time="2026-01-10T12:00:00Z",
        chunk_size=320,
        chunk_overlap=60,
    )
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].page == 1
    assert chunks[-1].page == 2
    assert chunks[0].source == "gdrive"
    assert chunks[0].doc_id == "doc-1"
    assert chunks[0].file_name == "handbook.pdf"
    assert chunks[0].mime_type == PDF_MIME
    assert chunks[0].modified_time == "2026-01-10T12:00:00Z"

    # Embedding prefix includes file_name while stored chunk_text stays clean.
    emb_in = embedding_text(chunks[0])
    assert emb_in.startswith("Document: handbook.pdf\n")
    assert not chunks[0].chunk_text.startswith("Document: handbook.pdf\n")
