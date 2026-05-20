"""Run the Mandi/Garo climate knowledge extraction pipeline."""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from .ingestion import ingest_file
from .prefilter import passes_prefilter
from .embedding_screen import (
    EmbeddingScreenConfig,
    screen_paragraphs_for_pipeline,
    create_sentence_candidates,
    compare_sentence_candidates_for_pipeline,
)
from .extractor import extract_entry
from .llm_extractor import (
    LlmExtractorConfig,
    check_ollama_preflight,
    extract_entry_llm,
    _get_gpu_stats,
)
from .validator import validate_entry
from .duplicate import find_duplicates
from .tracker import PerformanceTracker

_RAW_TEXT_LIMIT = 500
_STAGE_DIRS = {
    "ingestion":            "01_ingestion",
    "prefilter":            "02_structural_prefilter",
    "embedding":            "03_embedding_screen",
    "anchor_context":       "04_anchor_context",
    "candidate_comparison": "05_candidate_comparison",
    "extraction":           "06_llm_extraction",
    "validation":           "07_validation",
    "deduplication":        "08_deduplication",
    "reports":              "09_reports",
}


def run_pipeline(
    input_path: str,
    output_dir: str = "output",
    embedding_filter: bool = False,
    embedding_config: EmbeddingScreenConfig | None = None,
    extraction_mode: str | None = None,
    llm_config: LlmExtractorConfig | None = None,
    max_llm_candidates: int | None = None,
) -> dict:
    """Run the pipeline on one source document and write output files."""
    if extraction_mode is None:
        extraction_mode = os.environ.get("EXTRACTION_MODE", "mock").lower()

    input_document = Path(input_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    tracker = PerformanceTracker(str(input_path), str(output_path))

    tracker.start("ingestion")
    candidate_chunks, ingestion_warnings, source_document = ingest_file(input_document)
    tracker.stop("ingestion")
    chunk_debug_records = [_chunk_debug_record(chunk) for chunk in candidate_chunks]

    _write_json(
        output_path / "chunks_debug.json",
        chunk_debug_records,
    )

    accepted_entries: list[dict] = []
    rejected_chunks: list[dict] = []
    validation_errors: list[dict] = []
    extraction_candidates: list[dict] = []
    prefilter_accepted_chunks: list[dict] = []
    prefilter_rejected_chunks: list[dict] = []
    paragraph_accepted: list[dict] = []
    paragraph_rejected_emb: list[dict] = []
    paragraph_metrics: dict = {}
    sentence_candidates: list[dict] = []
    sentence_quality_rejected: list[dict] = []
    anchor_metrics: dict = {}
    comparison_accepted: list[dict] = []
    comparison_rejected: list[dict] = []
    comparison_metrics: dict = {}
    extracted_entries: list[dict] = []
    validation_rejected_chunks: list[dict] = []
    extraction_stage_rejected: list[dict] = []
    llm_metrics: dict = {
        "llm_calls": 0,
        "llm_failures": 0,
        "llm_timeouts": 0,
        "precheck_rejections": 0,
        "postcheck_rejections": 0,
        "estimated_prompt_chars": 0,
        "estimated_response_chars": 0,
        "_candidate_timings": [],
    }
    section_state: dict[str, str | None] = {}

    for chunk in candidate_chunks:
        tracker.start("prefilter")
        passes, failed_checks = passes_prefilter(chunk["text"], section_state)
        tracker.stop("prefilter")

        if not passes:
            rejection = _rejection_record(chunk, source_document, failed_checks)
            rejected_chunks.append(rejection)
            prefilter_rejected_chunks.append(rejection)
            continue

        extraction_candidates.append(chunk)
        prefilter_accepted_chunks.append(_chunk_debug_record(chunk))

    if embedding_filter:
        config = embedding_config or EmbeddingScreenConfig()
        if extraction_candidates:
            tracker.start("paragraph_screen")
            paragraph_accepted, paragraph_rejected_emb, paragraph_metrics = (
                screen_paragraphs_for_pipeline(extraction_candidates, config)
            )
            tracker.stop("paragraph_screen")

            tracker.start("anchor_context")
            sentence_candidates, sentence_quality_rejected, anchor_metrics = (
                create_sentence_candidates(paragraph_accepted, config)
            )
            tracker.stop("anchor_context")

            tracker.start("candidate_comparison")
            comparison_accepted, comparison_rejected, comparison_metrics = (
                compare_sentence_candidates_for_pipeline(sentence_candidates, config)
            )
            tracker.stop("candidate_comparison")

        rejected_chunks.extend(paragraph_rejected_emb)
        rejected_chunks.extend(sentence_quality_rejected)
        rejected_chunks.extend(comparison_rejected)
        extraction_candidates = [
            _candidate_to_extraction_chunk(candidate)
            for candidate in comparison_accepted
        ]

    llm_config_instance = (
        llm_config if llm_config is not None
        else (LlmExtractorConfig() if extraction_mode == "llm" else None)
    )

    # LLM mode: preflight check, GPU snapshot, progress header
    ollama_ok = True
    gpu_start: dict = {}
    if extraction_mode == "llm" and llm_config_instance is not None:
        llm_metrics["ollama_base_url"] = llm_config_instance.base_url
        llm_metrics["ollama_model"] = llm_config_instance.model

        print(f"[06_llm_extraction] Mode: llm")
        print(
            f"[06_llm_extraction] Ollama: {llm_config_instance.base_url}"
            f" | model: {llm_config_instance.model}"
        )

        reachable, model_available, _preflight_err = check_ollama_preflight(llm_config_instance)
        llm_metrics["ollama_reachable"] = reachable
        llm_metrics["model_available"] = model_available

        if not reachable:
            print(
                "[06_llm_extraction] Ollama is not reachable. "
                "Start Ollama with `ollama serve` or open the Ollama app."
            )
            ollama_ok = False
        elif not model_available:
            print(f"[06_llm_extraction] Model not found: {llm_config_instance.model}")
            print(f"[06_llm_extraction] Run: ollama pull {llm_config_instance.model}")
            ollama_ok = False
        else:
            print("[06_llm_extraction] Ollama reachable")
            print(f"[06_llm_extraction] Using model: {llm_config_instance.model}")

        if not ollama_ok:
            preflight_reason = (
                "Ollama is not reachable"
                if not reachable
                else f"Model not available: {llm_config_instance.model}"
            )
            for chunk in extraction_candidates:
                rej_record = _llm_rejection_record(
                    chunk, source_document,
                    {"reason": preflight_reason, "failed_checks": ["ollama_preflight_failed"]},
                    extraction_mode,
                )
                rejected_chunks.append(rej_record)
                extraction_stage_rejected.append(rej_record)

        gpu_start = _get_gpu_stats()

    # Determine which candidates to process (respecting optional max limit)
    n_available = len(extraction_candidates)
    if extraction_mode == "llm" and max_llm_candidates is not None:
        loop_candidates = extraction_candidates[:max_llm_candidates]
        if len(loop_candidates) < n_available:
            print(
                f"[06_llm_extraction] Candidate limit active: "
                f"processing first {max_llm_candidates} of {n_available} candidates"
            )
    else:
        loop_candidates = extraction_candidates

    n_to_process = len(loop_candidates)
    llm_metrics["processed_candidates"] = n_to_process
    llm_metrics["max_llm_candidates"] = max_llm_candidates

    if extraction_mode == "llm":
        print(f"[06_llm_extraction] Processing {n_to_process} candidates")

    # Choose the iteration list: skip loop entirely if preflight failed in llm mode
    _iter = (loop_candidates if ollama_ok else []) if extraction_mode == "llm" else extraction_candidates

    entry_counter = 1
    for idx, chunk in enumerate(_iter, 1):
        tracker.start("extraction")
        if extraction_mode == "llm":
            cid = chunk.get("candidate_id") or chunk.get("chunk_id", "?")
            anchor_preview = (chunk.get("anchor_text") or "")[:90].replace("\n", " ")
            print(f"[LLM {idx}/{n_to_process}] Sending candidate {cid}: {anchor_preview}")

            t0 = time.monotonic()
            entry, llm_rejection, prompt_chars, response_chars, llm_failed = extract_entry_llm(
                chunk, source_document, entry_counter, llm_config_instance
            )
            elapsed = time.monotonic() - t0

            is_precheck = (
                llm_rejection is not None
                and "non_knowledge_anchor" in llm_rejection.get("failed_checks", [])
            )
            is_timeout = (
                llm_rejection is not None
                and "llm_timeout" in llm_rejection.get("failed_checks", [])
            )
            is_postcheck = (
                llm_rejection is not None
                and "llm_postcheck_failed" in llm_rejection.get("failed_checks", [])
            )

            if is_precheck:
                print(f"[LLM {idx}/{n_to_process}] Skipped before Ollama: non_knowledge_anchor")
                llm_metrics["precheck_rejections"] += 1
            else:
                print(f"[LLM {idx}/{n_to_process}] Response received in {elapsed:.1f}s")
                llm_metrics["llm_calls"] += 1
                llm_metrics["estimated_prompt_chars"] += prompt_chars
                llm_metrics["estimated_response_chars"] += response_chars
                llm_metrics["_candidate_timings"].append(elapsed)

                if llm_failed:
                    llm_metrics["llm_failures"] += 1
                    if is_timeout:
                        llm_metrics["llm_timeouts"] += 1
                        print(f"[LLM {idx}/{n_to_process}] Failed: LLM request timed out")
                    else:
                        err = llm_rejection.get("llm_error", "unknown error")
                        print(f"[LLM {idx}/{n_to_process}] Failed: {err}")
                elif llm_rejection:
                    if is_postcheck:
                        llm_metrics["postcheck_rejections"] += 1
                    print(f"[LLM {idx}/{n_to_process}] Rejected: {llm_rejection.get('reason', '')}")
                else:
                    print(f"[LLM {idx}/{n_to_process}] Accepted")

            tracker.stop("extraction")

            if llm_rejection is not None:
                rej_record = _llm_rejection_record(
                    chunk, source_document, llm_rejection, extraction_mode
                )
                rejected_chunks.append(rej_record)
                extraction_stage_rejected.append(rej_record)
                continue
        else:
            entry = extract_entry(chunk, source_document, entry_counter)
            tracker.stop("extraction")

        extracted_entries.append(entry)

        tracker.start("validation")
        entry_errors = validate_entry(entry)
        tracker.stop("validation")

        if entry_errors:
            validation_errors.extend(entry_errors)
            rejection = _rejection_record(
                chunk, source_document, ["schema_validation_error"],
                reason=f"validation failed: {entry_errors[0]['error']}",
            )
            rejected_chunks.append(rejection)
            validation_rejected_chunks.append(rejection)
        else:
            accepted_entries.append(entry)
            entry_counter += 1

    # Post-loop: aggregate timing, GPU end snapshot, Done summary
    if extraction_mode == "llm":
        timings = llm_metrics.pop("_candidate_timings", [])
        llm_metrics["total_llm_seconds"] = round(sum(timings), 2)
        llm_metrics["average_llm_seconds"] = round(sum(timings) / len(timings), 2) if timings else 0.0
        llm_metrics["slowest_llm_seconds"] = round(max(timings), 2) if timings else 0.0

        gpu_end = _get_gpu_stats() if gpu_start.get("available") else {}
        llm_metrics["gpu"] = {
            "available": gpu_start.get("available", False),
            "name": gpu_start.get("name", ""),
            "memory_total_mb": gpu_start.get("memory_total_mb", 0),
            "memory_used_start_mb": gpu_start.get("memory_used_mb", 0),
            "memory_used_end_mb": gpu_end.get("memory_used_mb", 0),
            "peak_memory_used_mb": max(
                gpu_start.get("memory_used_mb", 0),
                gpu_end.get("memory_used_mb", 0),
            ),
            "utilization_start_percent": gpu_start.get("utilization_percent", 0),
            "utilization_end_percent": gpu_end.get("utilization_percent", 0),
        }

        n_acc = len(accepted_entries)
        n_rej = len(extraction_stage_rejected) + len(validation_rejected_chunks)
        n_fail = llm_metrics["llm_failures"]
        total_s = llm_metrics["total_llm_seconds"]
        print(
            f"[06_llm_extraction] Done: {n_acc} accepted | {n_rej} rejected"
            f" | {n_fail} failures | total {total_s:.1f}s"
        )
    else:
        llm_metrics.pop("_candidate_timings", None)

    tracker.start("deduplication")
    duplicate_candidates = find_duplicates(accepted_entries)
    tracker.stop("deduplication")

    tracker.start("reporting")
    _write_json(output_path / "accepted_entries.json", accepted_entries)
    _write_json(output_path / "rejected_chunks.json", rejected_chunks)
    _write_json(output_path / "validation_errors.json", validation_errors)
    _write_json(output_path / "duplicate_candidates.json", duplicate_candidates)
    _write_json(output_path / "ingestion_warnings.json", ingestion_warnings)
    _embedding_report_summary = (
        {
            "input_paragraphs": paragraph_metrics.get("input_paragraphs", 0),
            "rejected_chunks": (
                len(paragraph_rejected_emb)
                + len(sentence_quality_rejected)
                + len(comparison_rejected)
            ),
        }
        if embedding_filter else None
    )
    report_text = _build_report(
        source_document,
        candidate_chunks,
        accepted_entries,
        rejected_chunks,
        validation_errors,
        duplicate_candidates,
        ingestion_warnings,
        _embedding_report_summary,
    )
    (output_path / "extraction_report.md").write_text(report_text, encoding="utf-8")
    _write_stage_outputs(
        output_path,
        source_document=source_document,
        chunk_debug_records=chunk_debug_records,
        ingestion_warnings=ingestion_warnings,
        prefilter_accepted_chunks=prefilter_accepted_chunks,
        prefilter_rejected_chunks=prefilter_rejected_chunks,
        embedding_filter=embedding_filter,
        paragraph_accepted=paragraph_accepted,
        paragraph_rejected=paragraph_rejected_emb,
        paragraph_metrics=paragraph_metrics,
        sentence_candidates=sentence_candidates,
        sentence_quality_rejected=sentence_quality_rejected,
        anchor_metrics=anchor_metrics,
        comparison_accepted=comparison_accepted,
        comparison_rejected=comparison_rejected,
        comparison_metrics=comparison_metrics,
        extraction_mode=extraction_mode,
        extraction_stage_rejected=extraction_stage_rejected,
        llm_metrics=llm_metrics,
        extracted_entries=extracted_entries,
        accepted_entries=accepted_entries,
        validation_errors=validation_errors,
        validation_rejected_chunks=validation_rejected_chunks,
        duplicate_candidates=duplicate_candidates,
        rejected_chunks=rejected_chunks,
        report_text=report_text,
    )
    tracker.stop("reporting")

    input_suffix = input_document.suffix.lower()
    performance_report = tracker.to_dict(
        input_files=1,
        pdf_files=1 if input_suffix == ".pdf" else 0,
        txt_files=1 if input_suffix == ".txt" else 0,
        chunks_created=len(candidate_chunks),
        accepted_entries=len(accepted_entries),
        rejected_chunks=len(rejected_chunks),
        validation_errors=len(validation_errors),
        ingestion_warnings=len(ingestion_warnings),
    )
    performance_report["embedding_filter_enabled"] = embedding_filter
    performance_report["embedding_screened_chunks"] = paragraph_metrics.get("input_paragraphs", 0)
    performance_report["embedding_rejected_chunks"] = (
        len(paragraph_rejected_emb) + len(sentence_quality_rejected) + len(comparison_rejected)
    )
    performance_report["extraction_mode"] = extraction_mode
    if llm_metrics.get("gpu", {}).get("available"):
        performance_report["gpu"] = llm_metrics["gpu"]
    _write_json(output_path / "performance_report.json", performance_report)
    _write_json(
        _stage_dir(output_path, "reports") / "performance_report.json",
        performance_report,
    )

    return {
        "total_chunks":        len(candidate_chunks),
        "accepted":            len(accepted_entries),
        "rejected":            len(rejected_chunks),
        "validation_errors":   len(validation_errors),
        "duplicates":          len(duplicate_candidates),
        "ingestion_warnings":  len(ingestion_warnings),
        "embedding_screened":  paragraph_metrics.get("input_paragraphs", 0),
        "embedding_rejected":  (
            len(paragraph_rejected_emb)
            + len(sentence_quality_rejected)
            + len(comparison_rejected)
        ),
    }



def _candidate_to_extraction_chunk(candidate: dict) -> dict:
    return {
        **candidate,
        "chunk_id": candidate["candidate_id"],
        "text": candidate["anchor_text"],
        "raw_text": candidate["anchor_text"],
        "supporting_context": candidate.get("context_text", ""),
        "source_document": candidate.get("source_document", ""),
        "page": candidate.get("page", "page not available"),
        "file_type": candidate.get("file_type", "unknown"),
    }


def _chunk_debug_record(chunk: dict) -> dict:
    fallback_id = chunk.get("candidate_id") or f"chunk_{chunk.get('chunk_index', 0):04d}"
    text = chunk.get("text") or chunk.get("anchor_text") or chunk.get("raw_text") or ""
    return {
        "chunk_id":        chunk.get("chunk_id", fallback_id),
        "source_document": chunk.get("source_document", ""),
        "page":            chunk.get("page", "page not available"),
        "file_type":       chunk.get("file_type", "unknown"),
        "chunk_type":      chunk.get("chunk_type", "paragraph"),
        "raw_text":        text,
        "char_count":      chunk.get("char_count", len(text)),
    }


def _chunk_screen_record(chunk: dict, screen_result: dict) -> dict:
    record = _chunk_debug_record(chunk)
    record["embedding_screen"] = {
        "best_score": screen_result["best_score"],
        "probable_relevance": screen_result["probable_relevance"],
        "suggested_action": screen_result["suggested_action"],
        "top_matches": screen_result["top_matches"],
    }
    return record


def _stage_dir(output_path: Path, stage: str) -> Path:
    path = output_path / _STAGE_DIRS[stage]
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_stage_outputs(
    output_path: Path,
    *,
    source_document: str,
    chunk_debug_records: list[dict],
    ingestion_warnings: list[dict],
    prefilter_accepted_chunks: list[dict],
    prefilter_rejected_chunks: list[dict],
    embedding_filter: bool,
    paragraph_accepted: list[dict],
    paragraph_rejected: list[dict],
    paragraph_metrics: dict,
    sentence_candidates: list[dict],
    sentence_quality_rejected: list[dict],
    anchor_metrics: dict,
    comparison_accepted: list[dict],
    comparison_rejected: list[dict],
    comparison_metrics: dict,
    extraction_mode: str = "mock",
    extraction_stage_rejected: list[dict] | None = None,
    llm_metrics: dict | None = None,
    extracted_entries: list[dict],
    accepted_entries: list[dict],
    validation_errors: list[dict],
    validation_rejected_chunks: list[dict],
    duplicate_candidates: list[dict],
    rejected_chunks: list[dict],
    report_text: str,
) -> None:
    if extraction_stage_rejected is None:
        extraction_stage_rejected = []
    if llm_metrics is None:
        llm_metrics = {
            "llm_calls": 0,
            "llm_failures": 0,
            "estimated_prompt_chars": 0,
            "estimated_response_chars": 0,
        }
    # 01_ingestion
    ingestion_dir = _stage_dir(output_path, "ingestion")
    _write_json(ingestion_dir / "chunks_debug.json", chunk_debug_records)
    _write_json(ingestion_dir / "ingestion_warnings.json", ingestion_warnings)
    _write_json(ingestion_dir / "stage_summary.json", {
        "stage": "ingestion",
        "source_document": source_document,
        "chunks_created": len(chunk_debug_records),
        "ingestion_warnings": len(ingestion_warnings),
    })

    # 02_structural_prefilter
    prefilter_dir = _stage_dir(output_path, "prefilter")
    _write_json(prefilter_dir / "accepted_chunks.json", prefilter_accepted_chunks)
    _write_json(prefilter_dir / "rejected_chunks.json", prefilter_rejected_chunks)
    _write_json(prefilter_dir / "stage_summary.json", {
        "stage": "structural_prefilter",
        "input_chunks": len(chunk_debug_records),
        "accepted_chunks": len(prefilter_accepted_chunks),
        "rejected_chunks": len(prefilter_rejected_chunks),
    })

    embedding_dir = _stage_dir(output_path, "embedding")
    anchor_context_dir = _stage_dir(output_path, "anchor_context")
    candidate_comparison_dir = _stage_dir(output_path, "candidate_comparison")

    if embedding_filter:
        # 03_embedding_screen — paragraph-level triage only
        _write_json(embedding_dir / "input_chunks.json", prefilter_accepted_chunks)
        _write_json(embedding_dir / "paragraph_accepted.json", paragraph_accepted)
        _write_json(embedding_dir / "paragraph_rejected.json", paragraph_rejected)
        _write_json(embedding_dir / "metrics.json", paragraph_metrics)
        _write_json(embedding_dir / "stage_summary.json", {
            "stage": "embedding_screen",
            "enabled": True,
            "input_chunks": len(prefilter_accepted_chunks),
            "paragraphs_accepted": len(paragraph_accepted),
            "paragraphs_rejected": len(paragraph_rejected),
        })

        # 04_anchor_context — sentence windowing without embedding comparison
        _write_json(anchor_context_dir / "candidates.json", sentence_candidates)
        _write_json(anchor_context_dir / "rejected.json", sentence_quality_rejected)
        _write_json(anchor_context_dir / "metrics.json", anchor_metrics)
        _write_json(anchor_context_dir / "stage_summary.json", {
            "stage": "anchor_context",
            "enabled": True,
            "input_paragraphs": len(paragraph_accepted),
            "sentences_detected": anchor_metrics.get("sentences_detected", 0),
            "candidates_created": len(sentence_candidates),
            "sentences_rejected_noise": len(sentence_quality_rejected),
        })

        # 05_candidate_comparison — sentence relevance comparison
        _write_json(candidate_comparison_dir / "candidates.json", comparison_accepted)
        _write_json(candidate_comparison_dir / "rejected.json", comparison_rejected)
        _write_json(candidate_comparison_dir / "metrics.json", comparison_metrics)
        _write_json(candidate_comparison_dir / "stage_summary.json", {
            "stage": "candidate_comparison",
            "enabled": True,
            "input_candidates": len(sentence_candidates),
            "candidates_accepted": len(comparison_accepted),
            "candidates_rejected": len(comparison_rejected),
        })

        extraction_input_chunks = comparison_accepted
    else:
        _write_json(embedding_dir / "input_chunks.json", prefilter_accepted_chunks)
        _write_json(embedding_dir / "paragraph_accepted.json", [])
        _write_json(embedding_dir / "paragraph_rejected.json", [])
        _write_json(embedding_dir / "stage_summary.json", {
            "stage": "embedding_screen",
            "enabled": False,
            "input_chunks": len(prefilter_accepted_chunks),
        })

        _write_json(anchor_context_dir / "candidates.json", [])
        _write_json(anchor_context_dir / "rejected.json", [])
        _write_json(anchor_context_dir / "stage_summary.json", {
            "stage": "anchor_context",
            "enabled": False,
        })

        _write_json(candidate_comparison_dir / "candidates.json", [])
        _write_json(candidate_comparison_dir / "rejected.json", [])
        _write_json(candidate_comparison_dir / "stage_summary.json", {
            "stage": "candidate_comparison",
            "enabled": False,
        })

        extraction_input_chunks = prefilter_accepted_chunks

    # 06_llm_extraction
    extraction_dir = _stage_dir(output_path, "extraction")
    stage06_rejected = extraction_stage_rejected + validation_rejected_chunks
    _write_json(extraction_dir / "input_candidates.json", extraction_input_chunks)
    _write_json(extraction_dir / "extracted_entries.json", extracted_entries)
    _write_json(extraction_dir / "accepted.json", accepted_entries)
    _write_json(extraction_dir / "rejected.json", stage06_rejected)
    _write_json(extraction_dir / "metrics.json", {
        "stage": "llm_extraction",
        "mode": extraction_mode,
        "input_candidates": len(extraction_input_chunks),
        "accepted_records": len(accepted_entries),
        "rejected_records": len(stage06_rejected),
        **llm_metrics,
    })
    _write_json(extraction_dir / "stage_summary.json", {
        "stage": "llm_extraction",
        "mode": extraction_mode,
        "input_candidates": len(extraction_input_chunks),
        "extracted_entries": len(extracted_entries),
        "accepted_records": len(accepted_entries),
        "rejected_records": len(stage06_rejected),
        **llm_metrics,
    })

    # 07_validation
    validation_dir = _stage_dir(output_path, "validation")
    _write_json(validation_dir / "accepted_entries.json", accepted_entries)
    _write_json(validation_dir / "rejected_chunks.json", validation_rejected_chunks)
    _write_json(validation_dir / "validation_errors.json", validation_errors)
    _write_json(validation_dir / "stage_summary.json", {
        "stage": "validation",
        "input_entries": len(extracted_entries),
        "accepted_entries": len(accepted_entries),
        "rejected_chunks": len(validation_rejected_chunks),
        "validation_errors": len(validation_errors),
    })

    # 08_deduplication
    deduplication_dir = _stage_dir(output_path, "deduplication")
    _write_json(deduplication_dir / "input_entries.json", accepted_entries)
    _write_json(deduplication_dir / "duplicate_candidates.json", duplicate_candidates)
    _write_json(deduplication_dir / "stage_summary.json", {
        "stage": "deduplication",
        "input_entries": len(accepted_entries),
        "duplicate_candidate_pairs": len(duplicate_candidates),
    })

    # 09_reports
    reports_dir = _stage_dir(output_path, "reports")
    _write_json(reports_dir / "final_accepted_entries.json", accepted_entries)
    _write_json(reports_dir / "final_rejected_chunks.json", rejected_chunks)
    _write_json(reports_dir / "stage_summary.json", {
        "stage": "reports",
        "accepted_entries": len(accepted_entries),
        "rejected_chunks": len(rejected_chunks),
        "duplicate_candidate_pairs": len(duplicate_candidates),
    })
    (reports_dir / "extraction_report.md").write_text(report_text, encoding="utf-8")


def _llm_rejection_record(
    chunk: dict,
    source_document: str,
    rejection: dict,
    extraction_mode: str,
) -> dict:
    record: dict = {
        "status": "rejected",
        "candidate_id": chunk.get("candidate_id") or chunk.get("chunk_id", ""),
        "source_document": chunk.get("source_document") or source_document,
        "page": chunk.get("page", "page not available"),
        "anchor_text": chunk.get("anchor_text") or chunk.get("text", ""),
        "context_text": chunk.get("context_text") or chunk.get("supporting_context", ""),
        "reason": rejection.get("reason", "LLM extraction failed"),
        "failed_checks": rejection.get("failed_checks", []),
        "extraction_mode": extraction_mode,
    }
    if "llm_error" in rejection:
        record["llm_error"] = rejection["llm_error"]
    return record


def _rejection_record(
    chunk: dict,
    source_document: str,
    failed_checks: list[str],
    reason: str = "",
    details: dict | None = None,
) -> dict:
    rejection_reason = reason or _reason_from_checks(failed_checks)
    chunk_text = chunk.get("text", "")
    fallback_id = chunk.get("candidate_id") or f"chunk_{chunk.get('chunk_index', 0):04d}"

    record: dict = {
        "status":          "rejected",
        "reason":          rejection_reason,
        "failed_checks":   failed_checks,
        "chunk_id":        chunk.get("chunk_id", fallback_id),
        "source_document": source_document,
        "page":            chunk.get("page", "page not available"),
        "file_type":       chunk.get("file_type", "unknown"),
    }

    if len(chunk_text) <= _RAW_TEXT_LIMIT:
        record["raw_text"] = chunk_text
    else:
        record["raw_text_preview"] = chunk_text[:_RAW_TEXT_LIMIT]
        record["raw_text_truncated"] = True

    if details:
        record.update(details)

    return record


def _reason_from_checks(checks: list[str]) -> str:
    rejection_labels = {
        "references_section":                    "References section / bibliographic material",
        "bibliography_section":                  "Bibliography section",
        "research_methodology_section":          "Research methodology section",
        "author_affiliation_or_metadata":        "Author affiliation or document metadata",
        "acknowledgements_section":              "Acknowledgements section",
        "low_embedding_relevance":               "Low transformer relevance to grounding dataset",
        "not_mandi_specific":                   "No Mandi/Garo community reference",
        "not_climate_related":                  "No climate or agriculture domain keyword",
        "methodology_only":                     "Methodology-only content",
        "literature_review_only":               "Literature review content",
        "other_community":                      "Content about another community",
        "political_without_climate_knowledge": (
            "Political or land-rights content without climate knowledge"
        ),
        "generic_bangladesh_content":           "Generic Bangladesh content",
        "too_vague":                            "Too vague to stand alone",
        "no_practical_decision_value":          "No practical decision value",
        "unrelated_cultural_practice":          "Unrelated cultural or religious practice",
        "empty_or_unreadable_text":             "Empty or unreadable text",
        "schema_validation_error":              "Schema validation error",
        "llm_extraction_failed":               "LLM extraction failed (connection or parse error)",
    }
    return "; ".join(rejection_labels.get(check, check) for check in checks)


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_report(
    source_document: str,
    candidate_chunks: list,
    accepted_entries: list,
    rejected_chunks: list,
    validation_errors: list,
    duplicate_candidates: list,
    ingestion_warnings: list | None = None,
    embedding_summary: dict | None = None,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Extraction Report",
        "",
        f"**Source:** {source_document}  ",
        f"**Date:** {now}",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "|--------|-------|",
        f"| Total chunks processed | {len(candidate_chunks)} |",
        f"| Accepted entries | {len(accepted_entries)} |",
        f"| Rejected chunks | {len(rejected_chunks)} |",
        f"| Validation errors | {len(validation_errors)} |",
        f"| Duplicate candidate pairs | {len(duplicate_candidates)} |",
    ]
    if embedding_summary:
        screened = embedding_summary.get("input_paragraphs", embedding_summary.get("total_chunks", 0))
        rejected_before_extraction = embedding_summary.get(
            "rejected_chunks",
            embedding_summary.get("rejected_before_extraction", 0),
        )
        lines.extend([
            f"| Transformer-screened chunks | {screened} |",
            f"| Transformer rejected before extraction | {rejected_before_extraction} |",
        ])
    lines.extend([
        "",
        "## Accepted Entries",
        "",
    ])

    if accepted_entries:
        for entry in accepted_entries:
            statement = (
                entry.get("standardized_statement")
                or " ".join(entry.get("semantic_facts", []))
                or entry.get("raw_text", "")
            )
            preview = statement[:100].replace("\n", " ")
            confidence_label = entry["confidence_level"].split(" — ")[0]
            lines.append(
                f"- **{entry['id']}** | {entry['category']} | {confidence_label}  \n"
                f"  > {preview}..."
            )
    else:
        lines.append("_No entries accepted._")

    lines += ["", "## Rejection Reasons", ""]

    check_counts: dict[str, int] = {}
    for rejected_chunk in rejected_chunks:
        for check in rejected_chunk.get("failed_checks", []):
            check_counts[check] = check_counts.get(check, 0) + 1
    for check, count in sorted(check_counts.items(), key=lambda x: -x[1]):
        lines.append(f"- `{check}`: {count} chunk(s)")

    if duplicate_candidates:
        lines += ["", "## Duplicate Candidates", ""]
        for duplicate in duplicate_candidates:
            lines.append(
                f"- {duplicate['entry_id_a']} ↔ {duplicate['entry_id_b']} "
                f"(similarity: {duplicate['similarity_score']})"
            )

    if ingestion_warnings:
        lines += ["", "## Ingestion Warnings", ""]
        for warning in ingestion_warnings:
            page = warning["page"]
            page_label = (
                f"page {page}"
                if page not in ("not available", "not applicable") else page
            )
            lines.append(
                f"- `{warning['source_document']}` ({page_label}): {warning['warning']}"
            )

    return "\n".join(lines) + "\n"
