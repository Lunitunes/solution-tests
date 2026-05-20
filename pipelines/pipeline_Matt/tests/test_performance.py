"""Tests for performance_report.json produced by run_pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline import run_pipeline

_PASSING = (
    "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
    "Garo elders predict flooding by watching river levels and plant behaviour every year."
)

_REQUIRED_TOP_LEVEL = [
    "run_id", "input_path", "output_path",
    "total_runtime_seconds", "peak_memory_mb", "average_cpu_percent",
    "input_files", "pdf_files", "txt_files",
    "chunks_created", "accepted_entries", "rejected_chunks",
    "validation_errors", "ingestion_warnings", "stage_timings",
]

_REQUIRED_STAGES = [
    "ingestion_seconds", "chunking_seconds", "prefilter_seconds",
    "extraction_seconds", "validation_seconds",
    "deduplication_seconds", "reporting_seconds",
]


def _make_txt(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# File creation
# ---------------------------------------------------------------------------

def test_performance_report_is_created(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    assert (tmp_path / "out" / "performance_report.json").exists()


def test_performance_report_is_valid_json(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    raw = (tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8")
    report = json.loads(raw)
    assert isinstance(report, dict)


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------

def test_performance_report_has_required_top_level_fields(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    for field in _REQUIRED_TOP_LEVEL:
        assert field in report, f"Missing top-level field: {field}"


def test_performance_report_has_stage_timings(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    timings = report["stage_timings"]
    for stage in _REQUIRED_STAGES:
        assert stage in timings, f"Missing stage: {stage}"


def test_stage_timing_values_are_numeric(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    for stage, val in report["stage_timings"].items():
        assert isinstance(val, (int, float)), f"{stage} has non-numeric value: {val!r}"


def test_total_runtime_is_positive(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert report["total_runtime_seconds"] > 0


def test_run_id_is_nonempty(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert report["run_id"] and len(report["run_id"]) > 0


# ---------------------------------------------------------------------------
# Count fields match pipeline summary
# ---------------------------------------------------------------------------

def test_count_fields_match_pipeline_summary(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    summary = run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert report["chunks_created"] == summary["total_chunks"]
    assert report["accepted_entries"] == summary["accepted"]
    assert report["rejected_chunks"] == summary["rejected"]
    assert report["validation_errors"] == summary["validation_errors"]
    assert report["ingestion_warnings"] == summary["ingestion_warnings"]


def test_txt_file_counted_correctly(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert report["txt_files"] == 1
    assert report["pdf_files"] == 0
    assert report["input_files"] == 1


def test_pdf_file_counted_correctly(tmp_path):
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
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    assert report["pdf_files"] == 1
    assert report["txt_files"] == 0
    assert report["input_files"] == 1


# ---------------------------------------------------------------------------
# Existing outputs still produced
# ---------------------------------------------------------------------------

def test_all_output_files_still_produced_with_tracking(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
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
        "performance_report.json",
    ]:
        assert (out / name).exists(), f"Missing output file: {name}"


def test_pdf_pipeline_still_works_with_tracking(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    mock_page = MagicMock()
    mock_page.extract_text.return_value = (
        "Garo farmers observe seasonal flooding and move crops to elevated land each year."
    )
    reader = MagicMock()
    reader.pages = [mock_page]
    with patch("src.ingestion.PdfReader", return_value=reader):
        run_pipeline(str(pdf), str(tmp_path / "out"))
    assert (tmp_path / "out" / "performance_report.json").exists()
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    for field in _REQUIRED_TOP_LEVEL:
        assert field in report, f"Missing field in PDF report: {field}"


# ---------------------------------------------------------------------------
# memory_mb and cpu_percent may be null (psutil optional)
# ---------------------------------------------------------------------------

def test_peak_memory_mb_is_numeric_or_null(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    val = report["peak_memory_mb"]
    assert val is None or isinstance(val, (int, float))


def test_average_cpu_percent_is_numeric_or_null(tmp_path):
    f = _make_txt(tmp_path / "input.txt", _PASSING)
    run_pipeline(str(f), str(tmp_path / "out"))
    report = json.loads((tmp_path / "out" / "performance_report.json").read_text(encoding="utf-8"))
    val = report["average_cpu_percent"]
    assert val is None or isinstance(val, (int, float))
