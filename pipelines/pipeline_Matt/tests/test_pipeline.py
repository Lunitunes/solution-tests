"""Tests for pipeline output files produced by run_pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.embedding_screen import EmbeddingScreenConfig
from src.pipeline import run_pipeline


def _write_txt(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# Text that passes prefilter (Mandi/Garo + climate keyword)
_PASSING = (
    "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
    "Garo elders predict flooding by watching river levels and plant behaviour every year."
)

# Text with no community keyword — all chunks will be rejected
_GENERIC = (
    "References BBS 1992. Bangladesh Census.\n\n"
    "Rashid H.E. 1991. Geography of Bangladesh. University Press Limited."
)

# Text with methodology patterns should pass the structural prefilter
_METHODOLOGY = (
    "Materials and Methods: The questionnaire was distributed to 120 Mandi farmers "
    "to assess rainfall knowledge.\n\n"
    "Statistical analysis using SPSS confirmed p-value significance for crop yield data."
)


# ---------------------------------------------------------------------------
# chunks_debug.json
# ---------------------------------------------------------------------------

def test_chunks_debug_json_is_created(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    assert (tmp_path / "out" / "chunks_debug.json").exists()


def test_chunks_debug_json_has_required_fields(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "chunks_debug.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    for r in records:
        assert "chunk_id" in r
        assert "source_document" in r
        assert "page" in r
        assert "file_type" in r
        assert "raw_text" in r
        assert "char_count" in r


def test_chunks_debug_json_raw_text_matches_chunk_text(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "chunks_debug.json").read_text(encoding="utf-8"))
    for r in records:
        assert len(r["raw_text"]) == r["char_count"]


def test_pdf_chunks_debug_has_page_metadata(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_page = MagicMock()
    mock_page.extract_text.return_value = (
        "Mandi farmers observe seasonal flooding and move crops to higher land each year."
    )
    reader = MagicMock()
    reader.pages = [mock_page]
    with patch("src.ingestion.PdfReader", return_value=reader):
        run_pipeline(str(pdf), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "chunks_debug.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    assert records[0]["page"] == "1"
    assert records[0]["file_type"] == "pdf"


# ---------------------------------------------------------------------------
# rejected_chunks.json traceability
# ---------------------------------------------------------------------------

def test_rejected_chunks_have_raw_text(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _GENERIC)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    for r in records:
        assert "raw_text" in r or "raw_text_preview" in r


def test_rejected_chunks_have_page_and_source(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _GENERIC)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    for r in records:
        assert "page" in r
        assert "source_document" in r


def test_rejected_chunks_have_file_type(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _GENERIC)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    for r in records:
        assert "file_type" in r


def test_methodology_chunks_are_not_prefilter_rejected(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _METHODOLOGY)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert records == []


def test_embedding_filter_rejects_low_relevance_before_extraction(tmp_path, monkeypatch):
    f = _write_txt(
        tmp_path / "input.txt",
        (
            "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
            "This unrelated paragraph discusses office furniture procurement."
        ),
    )

    def fake_screen_paragraphs_for_pipeline(chunks, config):
        assert len(chunks) == 2
        accepted = [{
            **chunks[0],
            "paragraph_screen": {"best_score": 0.81, "threshold": 0.55, "top_matches": []},
        }]
        rejected = [{
            "status": "rejected",
            "filter_type": "progressive_anchor_context",
            "reason": "Below paragraph triage threshold",
            "failed_checks": ["low_paragraph_relevance"],
            "chunk_id": chunks[1]["chunk_id"],
            "source_document": chunks[1]["source_document"],
            "page": chunks[1]["page"],
            "file_type": chunks[1]["file_type"],
            "paragraph_best_score": 0.12,
            "paragraph_threshold": 0.55,
            "raw_text_preview": chunks[1]["text"],
        }]
        metrics = {
            "input_paragraphs": 2,
            "paragraphs_rejected_junk": 0,
            "paragraphs_below_triage_threshold": 1,
            "paragraphs_accepted": 1,
        }
        return accepted, rejected, metrics

    def fake_compare_sentence_candidates_for_pipeline(candidates, config):
        accepted = [
            {
                **c,
                "status": "candidate",
                "stage": "candidate_comparison",
                "comparison": {
                    "best_score": 0.81,
                    "threshold": 0.58,
                    "best_manual_parent_id": "MK-NF-001",
                    "suggested_category": "Rain Prediction",
                    "suggested_knowledge_type": "Traditional environmental observations",
                    "confidence_hint": "high",
                    "top_matches": [],
                },
            }
            for c in candidates
        ]
        return accepted, [], {
            "input_candidates": len(candidates),
            "candidates_accepted": len(candidates),
            "candidates_rejected": 0,
        }

    monkeypatch.setattr(
        "src.pipeline.screen_paragraphs_for_pipeline",
        fake_screen_paragraphs_for_pipeline,
    )
    monkeypatch.setattr(
        "src.pipeline.compare_sentence_candidates_for_pipeline",
        fake_compare_sentence_candidates_for_pipeline,
    )

    summary = run_pipeline(
        str(f),
        str(tmp_path / "out"),
        embedding_filter=True,
        embedding_config=EmbeddingScreenConfig(),
    )

    assert summary["accepted"] >= 1
    assert summary["embedding_screened"] == 2
    assert summary["embedding_rejected"] == 1

    rejected = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    para_rej = [r for r in rejected if "low_paragraph_relevance" in r.get("failed_checks", [])]
    assert len(para_rej) == 1
    assert para_rej[0]["reason"] == "Below paragraph triage threshold"
    assert para_rej[0]["paragraph_best_score"] == 0.12

    stage_summary = json.loads(
        (tmp_path / "out" / "03_embedding_screen" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert stage_summary["paragraphs_rejected"] == 1

    anchor_summary = json.loads(
        (tmp_path / "out" / "04_anchor_context" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert anchor_summary["enabled"] is True

    comparison_summary = json.loads(
        (tmp_path / "out" / "05_candidate_comparison" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert comparison_summary["candidates_accepted"] >= 1


def test_reference_continuation_uses_reference_reason(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _GENERIC)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert len(records) == 2
    for record in records:
        assert record["failed_checks"] == ["references_section"]
        assert record["reason"] == "References section / bibliographic material"


def test_rejected_chunk_raw_text_is_not_empty(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _GENERIC)
    run_pipeline(str(f), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    for r in records:
        text = r.get("raw_text") or r.get("raw_text_preview", "")
        assert len(text) > 0


# ---------------------------------------------------------------------------
# Output file completeness
# ---------------------------------------------------------------------------

def test_all_output_files_are_produced(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    out = tmp_path / "out"
    for name in [
        "accepted_entries.json",
        "rejected_chunks.json",
        "validation_errors.json",
        "duplicate_candidates.json",
        "extraction_report.md",
        "ingestion_warnings.json",
        "chunks_debug.json",
    ]:
        assert (out / name).exists(), f"Missing output file: {name}"


def test_stage_debug_folders_are_produced(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    out = tmp_path / "out"

    expected_stage_files = [
        "01_ingestion/chunks_debug.json",
        "01_ingestion/stage_summary.json",
        "02_structural_prefilter/accepted_chunks.json",
        "02_structural_prefilter/rejected_chunks.json",
        "03_embedding_screen/stage_summary.json",
        "04_anchor_context/stage_summary.json",
        "05_candidate_comparison/stage_summary.json",
        "06_llm_extraction/extracted_entries.json",
        "07_validation/accepted_entries.json",
        "07_validation/validation_errors.json",
        "08_deduplication/duplicate_candidates.json",
        "09_reports/final_accepted_entries.json",
        "09_reports/final_rejected_chunks.json",
        "09_reports/extraction_report.md",
        "09_reports/performance_report.json",
    ]
    for name in expected_stage_files:
        assert (out / name).exists(), f"Missing stage output file: {name}"


def test_schema_validation_still_passes_after_iteration4(tmp_path):
    f = _write_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    errors = json.loads((tmp_path / "out" / "validation_errors.json").read_text(encoding="utf-8"))
    assert errors == []


# ---------------------------------------------------------------------------
# PDF pipeline still works
# ---------------------------------------------------------------------------

def test_pdf_rejected_chunks_have_page_metadata(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_page = MagicMock()
    mock_page.extract_text.return_value = (
        "References BBS 1992. Bangladesh Census."
    )
    reader = MagicMock()
    reader.pages = [mock_page]
    with patch("src.ingestion.PdfReader", return_value=reader):
        run_pipeline(str(pdf), str(tmp_path / "out"))
    records = json.loads((tmp_path / "out" / "rejected_chunks.json").read_text(encoding="utf-8"))
    assert len(records) >= 1
    r = records[0]
    assert r["page"] == "1"
    assert r["file_type"] == "pdf"
    assert "raw_text" in r or "raw_text_preview" in r
