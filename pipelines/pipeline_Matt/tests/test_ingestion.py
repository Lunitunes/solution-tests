"""Tests for the ingestion layer (txt and pdf input)."""

from unittest.mock import MagicMock, patch
from pathlib import Path

import pytest

from src.ingestion import ingest_file
from src.extractor import extract_entry
from src.validator import validate_entry


# ---------------------------------------------------------------------------
# .txt input
# ---------------------------------------------------------------------------

def test_txt_input_produces_chunks(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text(
        "Garo farmers observe rainfall patterns every season.\n\n"
        "They plant crops after the first rains.",
        encoding="utf-8",
    )
    chunks, warnings, source = ingest_file(f)
    assert len(chunks) >= 1
    assert source == "sample.txt"
    assert warnings == []


def test_txt_chunks_have_page_not_available(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Mandi community plants seeds after monsoon rains each year.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all(c["page"] == "page not available" for c in chunks)


def test_txt_chunks_have_txt_file_type(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Garo farmers adapt to seasonal flooding by moving crops to higher land.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all(c["file_type"] == "txt" for c in chunks)


# ---------------------------------------------------------------------------
# .pdf input — mocked PdfReader
# ---------------------------------------------------------------------------

def _mock_reader(pages_text: list[str]) -> MagicMock:
    mock_pages = []
    for text in pages_text:
        p = MagicMock()
        p.extract_text.return_value = text
        mock_pages.append(p)
    reader = MagicMock()
    reader.pages = mock_pages
    return reader


def test_pdf_input_recognised(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader(["Garo community traditionally plants seeds after monsoon rains each year."])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, warnings, source = ingest_file(pdf)
    assert len(chunks) >= 1
    assert source == "doc.pdf"


def test_pdf_chunks_have_pdf_file_type(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader(["Mandi farmers observe soil moisture before sowing crops each season."])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    assert all(c["file_type"] == "pdf" for c in chunks)


def test_pdf_page_number_attached_to_chunks(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader([
        "Garo farmers observe flooding signs before moving crops to elevated land.",
        "Mandi elders predict rainfall by watching bird behaviour at dawn every year.",
    ])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    pages = {c["page"] for c in chunks}
    assert "1" in pages
    assert "2" in pages


def test_empty_pdf_page_produces_warning_not_crash(tmp_path):
    pdf = tmp_path / "empty_page.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader([""])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, warnings, _ = ingest_file(pdf)
    assert chunks == []
    assert len(warnings) == 1
    assert warnings[0]["warning"] == "No extractable text found on page"
    assert warnings[0]["page"] == "1"


def test_unreadable_pdf_produces_warning_not_crash(tmp_path):
    pdf = tmp_path / "bad.pdf"
    pdf.write_bytes(b"not a real pdf")
    with patch("src.ingestion.PdfReader", side_effect=Exception("cannot open")):
        chunks, warnings, _ = ingest_file(pdf)
    assert chunks == []
    assert len(warnings) == 1
    assert warnings[0]["warning"] == "PDF could not be opened"


# ---------------------------------------------------------------------------
# Unsupported file type
# ---------------------------------------------------------------------------

def test_unsupported_file_type_skipped(tmp_path):
    f = tmp_path / "report.docx"
    f.write_bytes(b"PK binary content")
    chunks, warnings, _ = ingest_file(f)
    assert chunks == []
    assert len(warnings) == 1
    assert warnings[0]["warning"] == "Unsupported file type skipped"


# ---------------------------------------------------------------------------
# Source page metadata flows through to accepted entries
# ---------------------------------------------------------------------------

def test_pdf_chunk_page_appears_in_extracted_entry():
    chunk = {
        "chunk_index": 0,
        "text": "Garo farmers observe rainfall every season and plant crops accordingly.",
        "page": "5",
        "file_type": "pdf",
    }
    entry = extract_entry(chunk, "source.pdf", 1)
    assert entry["source"]["page"] == "5"
    assert entry["source"]["citation"] == "source.pdf"


def test_txt_chunk_page_not_available_in_extracted_entry():
    chunk = {
        "chunk_index": 0,
        "text": "Mandi farmers traditionally plant seeds after monsoon rains each year.",
        "page": "page not available",
        "file_type": "txt",
    }
    entry = extract_entry(chunk, "source.txt", 1)
    assert entry["source"]["page"] == "page not available"


def test_chunk_without_page_key_defaults_to_not_available():
    chunk = {"chunk_index": 0, "text": "Garo community observes seasonal floods every year."}
    entry = extract_entry(chunk, "source.txt", 1)
    assert entry["source"]["page"] == "page not available"


# ---------------------------------------------------------------------------
# Schema validation still passes for PDF-derived entries
# ---------------------------------------------------------------------------

def test_schema_validation_passes_for_pdf_entry():
    chunk = {
        "chunk_index": 0,
        "text": (
            "During flood seasons, Garo families move seed stock to elevated storage. "
            "This practice is passed down through generations."
        ),
        "page": "3",
        "file_type": "pdf",
    }
    entry = extract_entry(chunk, "source.pdf", 1)
    errors = validate_entry(entry)
    assert errors == [], f"Unexpected validation errors: {errors}"


# ---------------------------------------------------------------------------
# New: chunk_id and source_document
# ---------------------------------------------------------------------------

def test_txt_chunks_have_chunk_id(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Mandi community plants seeds after monsoon rains each year.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all("chunk_id" in c for c in chunks)


def test_txt_chunk_id_contains_filename(tmp_path):
    f = tmp_path / "knowledge.txt"
    f.write_text("Garo farmers adapt to seasonal flooding by moving crops to higher land.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all("knowledge.txt" in c["chunk_id"] for c in chunks)


def test_txt_chunk_id_has_pna_page_marker(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Mandi farmers observe soil moisture before sowing crops each season.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all(":pNA:" in c["chunk_id"] for c in chunks)


def test_pdf_chunk_id_contains_page_number(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader([
        "Garo farmers observe flooding signs before moving crops to elevated land.",
        "Mandi elders predict rainfall by watching bird behaviour at dawn every year.",
    ])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    page1_chunks = [c for c in chunks if c["page"] == "1"]
    page2_chunks = [c for c in chunks if c["page"] == "2"]
    assert all(":p1:" in c["chunk_id"] for c in page1_chunks)
    assert all(":p2:" in c["chunk_id"] for c in page2_chunks)


def test_chunks_have_source_document(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Mandi farmers observe soil colour before planting crops each season.", encoding="utf-8")
    chunks, _, _ = ingest_file(f)
    assert all(c["source_document"] == "sample.txt" for c in chunks)


def test_pdf_chunks_have_source_document(tmp_path):
    pdf = tmp_path / "report.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    reader = _mock_reader(["Garo community plants crops after seasonal flooding recedes each year."])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    assert all(c["source_document"] == "report.pdf" for c in chunks)


def test_chunk_ids_are_unique_within_document(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text(
        "Mandi farmers plant seeds after monsoon rains each year in the region.\n\n"
        "Garo elders observe seasonal flooding and adapt their crop timing accordingly.",
        encoding="utf-8",
    )
    chunks, _, _ = ingest_file(f)
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# Repeated header/footer removal
# ---------------------------------------------------------------------------

def test_repeated_header_is_removed_from_pdf_chunks(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    header = "My Journal Vol 2 Issue 1, 2023"
    page1 = f"{header}\nGaro farmers plant crops after seasonal flooding recedes each year."
    page2 = f"{header}\nMandi elders predict rainfall by watching bird behaviour at dawn."
    reader = _mock_reader([page1, page2])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    all_text = " ".join(c["text"] for c in chunks)
    assert header.lower() not in all_text.lower()


def test_repeated_header_removal_is_generic_not_hardcoded(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    header = "Different Journal Name Entirely Vol 99"
    page1 = f"{header}\nMandi farmers observe soil texture before the planting season begins."
    page2 = f"{header}\nGaro elders predict seasonal rainfall using local bird behaviour patterns."
    reader = _mock_reader([page1, page2])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    all_text = " ".join(c["text"] for c in chunks)
    assert header.lower() not in all_text.lower()


def test_page_number_only_lines_are_removed(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    page1 = "1\nGaro farmers plant crops after seasonal rainfall arrives in the region each year."
    page2 = "2\nMandi elders predict flooding by watching the river level rise in the wet season."
    reader = _mock_reader([page1, page2])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    for c in chunks:
        assert c["text"].strip() not in ("1", "2", "- 1 -", "- 2 -")


def test_page_metadata_preserved_after_header_removal(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    header = "Academic Journal Title Vol 1 Issue 2"
    page1 = f"{header}\nGaro farmers observe flooding and move crops to elevated land each year."
    page2 = f"{header}\nMandi elders predict rainfall using bird behaviour in the local environment."
    reader = _mock_reader([page1, page2])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    pages = {c["page"] for c in chunks}
    assert "1" in pages
    assert "2" in pages


def test_nonrepeated_content_is_not_removed(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    page1 = "Garo farmers observe soil texture before the planting season begins each year."
    page2 = "Mandi elders predict seasonal rainfall using bird behaviour and cloud patterns."
    reader = _mock_reader([page1, page2])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    # Both pages have unique content — nothing should be removed
    assert len(chunks) >= 2


def test_single_page_pdf_skips_repeated_line_detection(tmp_path):
    pdf = tmp_path / "single.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    header = "Header That Appears Once Only"
    page1 = f"{header}\nGaro farmers plant crops after seasonal rainfall arrives in the region."
    reader = _mock_reader([page1])
    with patch("src.ingestion.PdfReader", return_value=reader):
        chunks, _, _ = ingest_file(pdf)
    # With only one page, no lines should be detected as repeated
    all_text = " ".join(c["text"] for c in chunks)
    assert header.lower() in all_text.lower()
