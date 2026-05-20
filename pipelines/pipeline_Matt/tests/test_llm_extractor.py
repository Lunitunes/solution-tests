"""Tests for the LLM extractor module and pipeline extraction mode dispatch."""

import json
import os
from unittest.mock import patch

import pytest

from src.llm_extractor import (
    LlmExtractorConfig,
    _assign_entry_id,
    _build_prompt,
    _check_anchor_quality,
    _get_gpu_stats,
    _parse_llm_response,
    _validate_llm_output,
    check_ollama_preflight,
    extract_entry_llm,
)


_CANDIDATE = {
    "candidate_id": "cand-001",
    "anchor_text": "Garo farmers sow Boro rice in December when the soil moisture is right.",
    "context_text": "This practice has been passed down through generations in Netrokona.",
    "source_document": "test-document.pdf",
    "page": "5",
    "comparison": {
        "suggested_category": "Crop Timing",
        "suggested_knowledge_type": "Agricultural adaptation strategies",
        "confidence_hint": "high",
        "top_matches": [],
    },
}

_ACCEPTED_RESPONSE = json.dumps({
    "status": "accepted",
    "entry": {
        "id": "AUTO-TEMP-001",
        "raw_text": "Garo farmers sow Boro rice in December when the soil moisture is right.",
        "semantic_facts": ["Garo farmers sow Boro rice in December based on soil moisture."],
        "location": "Netrokona, Bangladesh",
        "knowledge_type": "Agricultural adaptation strategies",
        "category": "Crop Timing",
        "exceptions": "",
        "confidence_level": "High",
        "confidence_note": "Direct statement of seasonal practice.",
        "source": {"citation": "test-document.pdf", "page": "5"},
        "keywords": ["rice", "soil", "december", "crop timing"],
    },
})

_REJECTED_RESPONSE = json.dumps({
    "status": "rejected",
    "reason": "Anchor is methodology text, not a knowledge claim.",
    "failed_checks": ["methodology_only"],
})


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def test_build_prompt_contains_anchor():
    prompt = _build_prompt(_CANDIDATE)
    assert "Garo farmers sow Boro rice" in prompt


def test_build_prompt_contains_context():
    prompt = _build_prompt(_CANDIDATE)
    assert "passed down through generations" in prompt


def test_build_prompt_contains_comparison_hints():
    prompt = _build_prompt(_CANDIDATE)
    assert "Crop Timing" in prompt


def test_build_prompt_contains_source_page():
    prompt = _build_prompt(_CANDIDATE)
    assert '"page": "5"' in prompt


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def test_parse_llm_response_accepted():
    result = _parse_llm_response(_ACCEPTED_RESPONSE)
    assert result["status"] == "accepted"
    assert "entry" in result


def test_parse_llm_response_rejected():
    result = _parse_llm_response(_REJECTED_RESPONSE)
    assert result["status"] == "rejected"
    assert "reason" in result
    assert "failed_checks" in result


def test_parse_llm_response_strips_markdown_fences():
    wrapped = f"```json\n{_ACCEPTED_RESPONSE}\n```"
    result = _parse_llm_response(wrapped)
    assert result["status"] == "accepted"


def test_parse_llm_response_strips_bare_fences():
    wrapped = f"```\n{_ACCEPTED_RESPONSE}\n```"
    result = _parse_llm_response(wrapped)
    assert result["status"] == "accepted"


def test_parse_llm_response_raises_on_unknown_status():
    with pytest.raises((ValueError, KeyError)):
        _parse_llm_response(json.dumps({"status": "maybe"}))


def test_parse_llm_response_raises_on_missing_status():
    with pytest.raises((ValueError, KeyError)):
        _parse_llm_response(json.dumps({"entry": {}}))


# ---------------------------------------------------------------------------
# Entry ID assignment
# ---------------------------------------------------------------------------

def test_assign_entry_id_replaces_placeholder():
    entry = {"id": "AUTO-TEMP-001", "raw_text": "test"}
    result = _assign_entry_id(entry, 7)
    assert result["id"] == "MK-CL-007"


def test_assign_entry_id_does_not_mutate_original():
    entry = {"id": "AUTO-TEMP-001"}
    _assign_entry_id(entry, 1)
    assert entry["id"] == "AUTO-TEMP-001"


# ---------------------------------------------------------------------------
# extract_entry_llm — accepted path
# ---------------------------------------------------------------------------

def test_extract_entry_llm_accepted():
    with patch("src.llm_extractor._call_ollama", return_value=(_ACCEPTED_RESPONSE, 500, 300)):
        entry, rejection, prompt_chars, response_chars, llm_failed = extract_entry_llm(
            _CANDIDATE, "test-document.pdf", 1
        )
    assert llm_failed is False
    assert rejection is None
    assert entry is not None
    assert entry["id"] == "MK-CL-001"


def test_extract_entry_llm_accepted_preserves_source_metadata():
    with patch("src.llm_extractor._call_ollama", return_value=(_ACCEPTED_RESPONSE, 500, 300)):
        entry, _, _, _, _ = extract_entry_llm(_CANDIDATE, "test-document.pdf", 1)
    assert entry["source"]["citation"] == "test-document.pdf"
    assert entry["source"]["page"] == "5"


def test_extract_entry_llm_accepted_returns_char_counts():
    with patch("src.llm_extractor._call_ollama", return_value=(_ACCEPTED_RESPONSE, 500, 300)):
        _, _, prompt_chars, response_chars, _ = extract_entry_llm(
            _CANDIDATE, "test-document.pdf", 1
        )
    assert prompt_chars == 500
    assert response_chars == 300


# ---------------------------------------------------------------------------
# extract_entry_llm — rejected path
# ---------------------------------------------------------------------------

def test_extract_entry_llm_rejected_by_llm():
    with patch("src.llm_extractor._call_ollama", return_value=(_REJECTED_RESPONSE, 400, 80)):
        entry, rejection, _, _, llm_failed = extract_entry_llm(
            _CANDIDATE, "test-document.pdf", 1
        )
    assert llm_failed is False
    assert entry is None
    assert rejection["status"] == "rejected"
    assert rejection["reason"] == "Anchor is methodology text, not a knowledge claim."


# ---------------------------------------------------------------------------
# extract_entry_llm — failure path
# ---------------------------------------------------------------------------

def test_extract_entry_llm_connection_failure():
    with patch("src.llm_extractor._call_ollama", side_effect=Exception("connection refused")):
        entry, rejection, prompt_chars, response_chars, llm_failed = extract_entry_llm(
            _CANDIDATE, "test-document.pdf", 1
        )
    assert llm_failed is True
    assert entry is None
    assert "LLM extraction failed" in rejection["reason"]
    assert "llm_extraction_failed" in rejection["failed_checks"]
    assert response_chars == 0


def test_extract_entry_llm_bad_json_failure():
    with patch("src.llm_extractor._call_ollama", return_value=("not json at all", 400, 15)):
        entry, rejection, _, _, llm_failed = extract_entry_llm(
            _CANDIDATE, "test-document.pdf", 1
        )
    assert llm_failed is True
    assert entry is None


# ---------------------------------------------------------------------------
# Pipeline mock mode — stage 06 outputs include mode and llm_calls fields
# ---------------------------------------------------------------------------

def test_pipeline_mock_mode_stage_summary_has_mode(tmp_path):
    from src.pipeline import run_pipeline

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
        "Garo elders predict flooding by watching river levels every year.",
        encoding="utf-8",
    )
    run_pipeline(str(f), str(tmp_path / "out"), extraction_mode="mock")

    summary = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert summary["mode"] == "mock"
    assert "llm_calls" in summary
    assert summary["llm_calls"] == 0


def test_pipeline_mock_mode_metrics_written(tmp_path):
    from src.pipeline import run_pipeline

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )
    run_pipeline(str(f), str(tmp_path / "out"), extraction_mode="mock")

    metrics = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["mode"] == "mock"
    assert metrics["llm_failures"] == 0


def test_pipeline_mock_mode_accepted_entries_produced(tmp_path):
    from src.pipeline import run_pipeline

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
        "Garo elders predict flooding by watching river levels every year.",
        encoding="utf-8",
    )
    summary = run_pipeline(str(f), str(tmp_path / "out"), extraction_mode="mock")
    assert summary["accepted"] >= 1


def test_pipeline_env_var_default_is_mock(tmp_path, monkeypatch):
    from src.pipeline import run_pipeline

    monkeypatch.delenv("EXTRACTION_MODE", raising=False)
    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )
    run_pipeline(str(f), str(tmp_path / "out"))

    summary_path = tmp_path / "out" / "06_llm_extraction" / "stage_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "mock"


# ---------------------------------------------------------------------------
# Pipeline LLM mode — mocked Ollama, verifies dispatch and metrics
# ---------------------------------------------------------------------------

def test_pipeline_llm_mode_dispatches_to_llm(tmp_path):
    from src.pipeline import run_pipeline
    from src.llm_extractor import LlmExtractorConfig

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )

    with patch("src.llm_extractor._call_ollama", return_value=(_ACCEPTED_RESPONSE, 600, 300)):
        run_pipeline(
            str(f),
            str(tmp_path / "out"),
            extraction_mode="llm",
            llm_config=LlmExtractorConfig(),
        )

    summary = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert summary["mode"] == "llm"
    assert summary["llm_calls"] >= 1
    assert summary["llm_failures"] == 0


def test_pipeline_llm_mode_failure_does_not_crash(tmp_path):
    from src.pipeline import run_pipeline
    from src.llm_extractor import LlmExtractorConfig

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )

    with patch("src.llm_extractor._call_ollama", side_effect=Exception("no server")):
        summary = run_pipeline(
            str(f),
            str(tmp_path / "out"),
            extraction_mode="llm",
            llm_config=LlmExtractorConfig(),
        )

    stage_summary = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert stage_summary["llm_failures"] >= 1
    # LLM failed candidates appear in rejected.json
    rejected = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "rejected.json").read_text(encoding="utf-8")
    )
    llm_failed = [r for r in rejected if "llm_extraction_failed" in r.get("failed_checks", [])]
    assert len(llm_failed) >= 1


def test_pipeline_llm_mode_llm_rejection_recorded(tmp_path):
    from src.pipeline import run_pipeline
    from src.llm_extractor import LlmExtractorConfig

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )

    with patch("src.llm_extractor._call_ollama", return_value=(_REJECTED_RESPONSE, 500, 80)):
        run_pipeline(
            str(f),
            str(tmp_path / "out"),
            extraction_mode="llm",
            llm_config=LlmExtractorConfig(),
        )

    rejected = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "rejected.json").read_text(encoding="utf-8")
    )
    assert len(rejected) >= 1
    r = rejected[0]
    assert r["extraction_mode"] == "llm"
    assert "anchor_text" in r
    assert "reason" in r


# ---------------------------------------------------------------------------
# Pre-LLM anchor quality check
# ---------------------------------------------------------------------------

def test_check_anchor_quality_passes_good_anchor():
    anchor = "Garo farmers sow Boro rice in December when the soil moisture is right."
    assert _check_anchor_quality(anchor) is None


def test_check_anchor_quality_rejects_short_anchor():
    result = _check_anchor_quality("Too short text.")
    assert result is not None
    assert "non_knowledge_anchor" in result["failed_checks"]


def test_check_anchor_quality_rejects_abstract_pattern():
    result = _check_anchor_quality(
        "Abstract: This article explores climate variability and adaptation strategies in Bangladesh."
    )
    assert result is not None
    assert "non_knowledge_anchor" in result["failed_checks"]


def test_check_anchor_quality_rejects_questionnaire_pattern():
    result = _check_anchor_quality(
        "The questionnaire was administered to sixty respondents in Netrokona district."
    )
    assert result is not None
    assert "non_knowledge_anchor" in result["failed_checks"]


def test_check_anchor_quality_rejects_title_pattern():
    result = _check_anchor_quality(
        "Traditional farming system of Garo tribe in Netrokona district of Bangladesh."
    )
    assert result is not None
    assert "non_knowledge_anchor" in result["failed_checks"]


def test_check_anchor_quality_returns_anchor_text_in_rejection():
    anchor = "Short."
    result = _check_anchor_quality(anchor)
    assert result["anchor_text"] == anchor


# ---------------------------------------------------------------------------
# Post-LLM output validation
# ---------------------------------------------------------------------------

_GOOD_ENTRY = {
    "raw_text": "Garo farmers sow Boro rice in December when the soil moisture is right.",
    "semantic_facts": ["Garo farmers sow Boro rice based on soil moisture."],
    "location": "Netrokona, Bangladesh",
    "knowledge_type": "Agricultural adaptation strategies",
    "category": "Crop Timing",
    "exceptions": "",
    "confidence_level": "High",
    "confidence_note": "Direct.",
    "keywords": ["rice", "soil", "december", "crop timing"],
}

_ANCHOR = "Garo farmers sow Boro rice in December when the soil moisture is right."


def test_validate_llm_output_passes_good_entry():
    assert _validate_llm_output(_GOOD_ENTRY, _ANCHOR) == []


def test_validate_llm_output_fails_empty_raw_text():
    entry = {**_GOOD_ENTRY, "raw_text": ""}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "raw_text_empty" in checks


def test_validate_llm_output_fails_raw_text_not_in_anchor():
    entry = {**_GOOD_ENTRY, "raw_text": "Completely invented text not in anchor at all."}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "raw_text_not_grounded_in_anchor" in checks


def test_validate_llm_output_fails_too_few_keywords():
    entry = {**_GOOD_ENTRY, "keywords": ["rice", "soil"]}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "keywords_count_invalid" in checks


def test_validate_llm_output_fails_too_many_keywords():
    entry = {**_GOOD_ENTRY, "keywords": ["a", "b", "c", "d", "e", "f", "g"]}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "keywords_count_invalid" in checks


def test_validate_llm_output_fails_invalid_confidence():
    entry = {**_GOOD_ENTRY, "confidence_level": "Very High"}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "confidence_level_invalid" in checks


def test_validate_llm_output_fails_empty_category():
    entry = {**_GOOD_ENTRY, "category": ""}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "category_empty" in checks


def test_validate_llm_output_fails_empty_knowledge_type():
    entry = {**_GOOD_ENTRY, "knowledge_type": ""}
    checks = _validate_llm_output(entry, _ANCHOR)
    assert "knowledge_type_empty" in checks


# ---------------------------------------------------------------------------
# Pre-check rejection flows through extract_entry_llm
# ---------------------------------------------------------------------------

def test_extract_entry_llm_precheck_rejection_skips_ollama():
    short_candidate = {**_CANDIDATE, "anchor_text": "Too short."}
    with patch("src.llm_extractor._call_ollama") as mock_call:
        entry, rejection, prompt_chars, response_chars, llm_failed = extract_entry_llm(
            short_candidate, "doc.pdf", 1
        )
        mock_call.assert_not_called()
    assert llm_failed is False
    assert entry is None
    assert "non_knowledge_anchor" in rejection["failed_checks"]
    assert prompt_chars == 0
    assert response_chars == 0


# ---------------------------------------------------------------------------
# Post-check rejection
# ---------------------------------------------------------------------------

def test_extract_entry_llm_postcheck_rejection():
    bad_response = json.dumps({
        "status": "accepted",
        "entry": {
            **json.loads(_ACCEPTED_RESPONSE)["entry"],
            "raw_text": "This text is completely different from anchor and not a substring.",
        },
    })
    with patch("src.llm_extractor._call_ollama", return_value=(bad_response, 500, 300)):
        entry, rejection, _, _, llm_failed = extract_entry_llm(_CANDIDATE, "doc.pdf", 1)
    assert llm_failed is False
    assert entry is None
    assert "llm_postcheck_failed" in rejection["failed_checks"]


# ---------------------------------------------------------------------------
# Timeout detection
# ---------------------------------------------------------------------------

def test_extract_entry_llm_timeout_sets_correct_check():
    import socket
    with patch("src.llm_extractor._call_ollama", side_effect=socket.timeout("timed out")):
        entry, rejection, _, _, llm_failed = extract_entry_llm(_CANDIDATE, "doc.pdf", 1)
    assert llm_failed is True
    assert "llm_timeout" in rejection["failed_checks"]
    assert rejection["reason"] == "LLM request timed out"


# ---------------------------------------------------------------------------
# Preflight check (mocked)
# ---------------------------------------------------------------------------

def test_check_ollama_preflight_reachable_model_found():
    body = json.dumps({"models": [{"name": "llama3.1:8b"}]}).encode()
    mock_resp = patch(
        "urllib.request.urlopen",
        return_value=type("R", (), {"read": lambda self: body, "__enter__": lambda self: self, "__exit__": lambda *a: None})(),
    )
    config = LlmExtractorConfig(base_url="http://localhost:11434", model="llama3.1:8b", timeout=10)
    with mock_resp:
        reachable, model_available, err = check_ollama_preflight(config)
    assert reachable is True
    assert model_available is True


def test_check_ollama_preflight_unreachable():
    with patch("urllib.request.urlopen", side_effect=Exception("connection refused")):
        reachable, model_available, err = check_ollama_preflight(LlmExtractorConfig())
    assert reachable is False
    assert model_available is False


# ---------------------------------------------------------------------------
# GPU stats (mocked nvidia-smi)
# ---------------------------------------------------------------------------

def test_get_gpu_stats_unavailable_when_nvidia_smi_missing():
    with patch("subprocess.run", side_effect=FileNotFoundError("nvidia-smi not found")):
        stats = _get_gpu_stats()
    assert stats == {"available": False}


def test_get_gpu_stats_parses_valid_output():
    import subprocess
    mock_result = type("R", (), {
        "returncode": 0,
        "stdout": "NVIDIA GeForce RTX 3090, 45, 8192, 24576\n",
    })()
    with patch("subprocess.run", return_value=mock_result):
        stats = _get_gpu_stats()
    assert stats["available"] is True
    assert stats["name"] == "NVIDIA GeForce RTX 3090"
    assert stats["utilization_percent"] == 45
    assert stats["memory_used_mb"] == 8192
    assert stats["memory_total_mb"] == 24576


# ---------------------------------------------------------------------------
# Pipeline: max_llm_candidates limit
# ---------------------------------------------------------------------------

def test_pipeline_llm_mode_max_candidates_limits_calls(tmp_path):
    from src.pipeline import run_pipeline
    from src.llm_extractor import LlmExtractorConfig

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.\n\n"
        "Garo elders predict flooding by watching river levels and plant behaviour every year.\n\n"
        "The Garo community plants jhum crops based on seasonal rainfall and moon cycles.",
        encoding="utf-8",
    )

    calls = []

    def fake_call_ollama(prompt, config):
        calls.append(prompt)
        return _ACCEPTED_RESPONSE, len(prompt), len(_ACCEPTED_RESPONSE)

    with patch("src.llm_extractor._call_ollama", side_effect=fake_call_ollama):
        run_pipeline(
            str(f),
            str(tmp_path / "out"),
            extraction_mode="llm",
            llm_config=LlmExtractorConfig(),
            max_llm_candidates=1,
        )

    metrics = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["max_llm_candidates"] == 1
    assert metrics["processed_candidates"] == 1


# ---------------------------------------------------------------------------
# Pipeline: new metrics fields present in mock mode
# ---------------------------------------------------------------------------

def test_pipeline_mock_mode_has_extended_metrics(tmp_path):
    from src.pipeline import run_pipeline

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )
    run_pipeline(str(f), str(tmp_path / "out"), extraction_mode="mock")

    metrics = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "metrics.json").read_text(encoding="utf-8")
    )
    for field in ("llm_timeouts", "precheck_rejections", "postcheck_rejections"):
        assert field in metrics, f"Missing metrics field: {field}"


# ---------------------------------------------------------------------------
# Pipeline: preflight failure rejects all candidates cleanly
# ---------------------------------------------------------------------------

def test_pipeline_llm_preflight_failure_rejects_all(tmp_path):
    from src.pipeline import run_pipeline
    from src.llm_extractor import LlmExtractorConfig

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )

    with patch("src.pipeline.check_ollama_preflight", return_value=(False, False, "refused")):
        summary = run_pipeline(
            str(f),
            str(tmp_path / "out"),
            extraction_mode="llm",
            llm_config=LlmExtractorConfig(),
        )

    assert summary["accepted"] == 0
    rejected = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "rejected.json").read_text(encoding="utf-8")
    )
    preflight_rej = [r for r in rejected if "ollama_preflight_failed" in r.get("failed_checks", [])]
    assert len(preflight_rej) >= 1


# ---------------------------------------------------------------------------
# Live Ollama integration — skipped unless OLLAMA_TEST=1
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.environ.get("OLLAMA_TEST") != "1",
    reason="Requires OLLAMA_TEST=1 and a running Ollama instance",
)
def test_pipeline_llm_mode_live_integration(tmp_path):
    from src.pipeline import run_pipeline

    f = tmp_path / "input.txt"
    f.write_text(
        "Mandi farmers observe rainfall patterns each season to decide when to sow crops.",
        encoding="utf-8",
    )
    run_pipeline(str(f), str(tmp_path / "out"), extraction_mode="llm")

    summary = json.loads(
        (tmp_path / "out" / "06_llm_extraction" / "stage_summary.json").read_text(encoding="utf-8")
    )
    assert summary["mode"] == "llm"
    assert summary["llm_calls"] >= 1
