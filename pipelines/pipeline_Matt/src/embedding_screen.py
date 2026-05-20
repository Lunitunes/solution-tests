"""Embedding-based relevance screening against the grounding dataset."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

THRESHOLDS = {
    "high": 0.70,
    "possible": 0.55,
}

RELEVANCE_ORDER = {
    "low": 0,
    "possible": 1,
    "high": 2,
}


@dataclass(frozen=True)
class EmbeddingScreenConfig:
    dataset_path: str = "data/combined_fixed_dataset.json"
    index_path: str = "data/indexes/combined_fixed_dataset.faiss"
    records_path: str = "data/indexes/combined_fixed_dataset_records.json"
    top_k: int = 5
    min_relevance: str = "possible"
    paragraph_triage_threshold: float = 0.55
    sentence_anchor_threshold: float = 0.58
    context_window: int = 1
    merge_nearby_anchors: bool = True
    max_anchor_gap: int = 2


def load_json(path: str | Path, label: str) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"{label} file not found: {file_path}")
    return json.loads(file_path.read_text(encoding="utf-8"))


def load_dataset(path: str | Path) -> list[dict]:
    data = load_json(path, "dataset")
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"dataset at {path} must be a non-empty JSON array")
    return data


def load_chunks(path: str | Path) -> list[dict]:
    """Load chunks from JSON for the standalone screening command."""
    data = load_json(path, "chunks")
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"chunks file at {path} must be a non-empty JSON array")

    normalised: list[dict] = []
    for i, item in enumerate(data):
        if isinstance(item, str):
            normalised.append({
                "chunk_id": f"chunk_{i + 1:03d}",
                "source_file": "unknown",
                "page": "unknown",
                "text": item,
            })
        elif isinstance(item, dict):
            normalised.append(item)
    return normalised


def build_embedding_records(dataset: list[dict]) -> list[dict]:
    """Convert dataset entries into one embedding record per semantic fact."""
    records: list[dict] = []
    for entry in dataset:
        entry_id = entry.get("id", f"entry_{len(records)}")
        common = {
            "parent_id": entry_id,
            "category": entry.get("category", ""),
            "knowledge_type": entry.get("knowledge_type", ""),
            "source": entry.get("source", {}),
        }
        facts = entry.get("semantic_facts") or []
        if facts:
            for n, fact in enumerate(facts, start=1):
                text = fact.strip()
                if text:
                    records.append({
                        "embedding_id": f"{entry_id}__SF{n:03d}",
                        "text": text,
                        **common,
                    })
        else:
            text = entry.get("raw_text", "").strip()
            if text:
                records.append({
                    "embedding_id": entry_id,
                    "text": text,
                    **common,
                })
    return records


def build_index(embeddings):
    """Build a FAISS flat inner-product index from normalised embeddings."""
    import faiss
    import numpy as np

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index


def save_index(index, index_path: str | Path, records: list[dict], records_path: str | Path) -> None:
    import faiss

    index_file = Path(index_path)
    records_file = Path(records_path)
    index_file.parent.mkdir(parents=True, exist_ok=True)
    records_file.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_file))
    records_file.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_index(index_path: str | Path, records_path: str | Path):
    import faiss

    index = faiss.read_index(str(index_path))
    records = load_json(records_path, "embedding records")
    return index, records


def get_or_build_index(
    records: list[dict],
    model,
    index_path: str | Path,
    records_path: str | Path,
):
    """Load a reusable FAISS index or rebuild it when the cache is stale."""
    index_file = Path(index_path)
    records_file = Path(records_path)
    if index_file.exists() and records_file.exists():
        index, saved_records = load_index(index_file, records_file)
        if index.ntotal == len(saved_records) == len(records):
            return index, saved_records

    texts = [record["text"] for record in records]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )
    index = build_index(embeddings)
    save_index(index, index_file, records, records_file)
    return index, records


def assign_relevance(score: float) -> tuple[str, str]:
    if score >= THRESHOLDS["high"]:
        return "high", "send_to_extraction"
    if score >= THRESHOLDS["possible"]:
        return "possible", "manual_review"
    return "low", "manual_review_or_reject"


def relevance_passes(label: str, min_relevance: str = "possible") -> bool:
    if min_relevance not in RELEVANCE_ORDER:
        raise ValueError(
            f"min_relevance must be one of {sorted(RELEVANCE_ORDER)}, got {min_relevance!r}"
        )
    return RELEVANCE_ORDER.get(label, -1) >= RELEVANCE_ORDER[min_relevance]


def screen_chunks(chunks: list[dict], model, index, records: list[dict], top_k: int) -> list[dict]:
    import numpy as np

    texts = [chunk.get("text") or chunk.get("raw_text") or "" for chunk in chunks]
    if not texts:
        return []

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )
    scores_matrix, indices_matrix = index.search(
        embeddings.astype(np.float32),
        top_k,
    )

    results: list[dict] = []
    for i, chunk in enumerate(chunks):
        top_matches = []
        for rank, (score, idx) in enumerate(zip(scores_matrix[i], indices_matrix[i])):
            if idx < 0:
                continue
            record = records[idx]
            matched_text = record["text"]
            top_matches.append({
                "rank": rank + 1,
                "embedding_id": record["embedding_id"],
                "parent_id": record["parent_id"],
                "score": round(float(score), 4),
                "category": record["category"],
                "knowledge_type": record["knowledge_type"],
                "matched_fact": (
                    matched_text[:250] + "..."
                    if len(matched_text) > 250
                    else matched_text
                ),
                "source": record["source"],
            })

        best_score = top_matches[0]["score"] if top_matches else 0.0
        relevance, action = assign_relevance(best_score)
        results.append({
            "chunk_id": chunk.get("chunk_id", f"chunk_{i + 1:03d}"),
            "source_file": chunk.get("source_document") or chunk.get("source_file", "unknown"),
            "page": chunk.get("page", "unknown"),
            "chunk_text": chunk.get("text") or chunk.get("raw_text") or "",
            "top_matches": top_matches,
            "best_score": best_score,
            "probable_relevance": relevance,
            "suggested_action": action,
        })

    return results


def _raw_text(chunk: dict) -> str:
    return chunk.get("text") or chunk.get("raw_text") or ""


def _preview(text: str, limit: int = 500) -> str:
    return text[:limit]


def _junk_checks(text: str) -> list[str]:
    stripped = " ".join(text.split())
    lower = stripped.lower()
    if not stripped or len(stripped) < 30:
        return ["empty_or_extremely_short_text"]

    checks: list[str] = []
    if re.match(r"^(references|bibliography|literature cited)\b", lower):
        checks.append("references_section")
    if lower in {"references", "bibliography"}:
        checks.append("references_section")

    url_count = len(re.findall(r"https?://|www\.|doi(?:\.org|:)", lower))
    if url_count >= 2 or (url_count >= 1 and len(stripped) < 220):
        checks.append("doi_or_url_heavy_metadata")

    citation_like = len(re.findall(r"\b(?:19|20)\d{2}\b|(?:vol\.|journal|press|university|pp\.|et al\.)", lower))
    sentences = max(1, len(_split_sentences(stripped)))
    if citation_like >= 4 and citation_like / sentences >= 1.5:
        checks.append("mostly_citation_reference_text")

    header_terms = ["issn", "journal of", "volume", "copyright", "all rights reserved"]
    if len(stripped) < 180 and any(term in lower for term in header_terms):
        checks.append("journal_header_footer")

    return checks


def _junk_reason(checks: list[str]) -> str:
    if "references_section" in checks:
        return "References section / bibliographic material"
    if "doi_or_url_heavy_metadata" in checks:
        return "DOI or URL-heavy metadata"
    if "journal_header_footer" in checks:
        return "Journal header/footer"
    if "mostly_citation_reference_text" in checks:
        return "Mostly citation/reference text"
    return "Empty or extremely short text"


def _rejected_record(
    chunk: dict,
    reason: str,
    failed_checks: list[str],
    *,
    details: dict | None = None,
) -> dict:
    text = _raw_text(chunk)
    record = {
        "status": "rejected",
        "filter_type": "progressive_anchor_context",
        "reason": reason,
        "failed_checks": failed_checks,
        "chunk_id": chunk.get("chunk_id", "unknown"),
        "source_document": chunk.get("source_document") or chunk.get("source_file", "unknown"),
        "page": chunk.get("page", "page not available"),
        "file_type": chunk.get("file_type", "unknown"),
        "raw_text_preview": _preview(text),
    }
    if details:
        record.update(details)
    return record


def _split_sentences(text: str) -> list[dict]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", normalized)
    sentences = []
    for index, sentence in enumerate(part.strip() for part in parts if part.strip()):
        sentences.append({
            "id": f"s{index + 1:03d}",
            "index": index,
            "text": sentence,
        })
    return sentences


_SECTION_HEADING_RE = re.compile(
    r"^(abstract|keywords?|introduction|methodology|methods?|"
    r"conclusions?|acknowledgements?|references|bibliography)\s*[:.]?\s*$"
)


def _sentence_noise_checks(sentence: str) -> list[str]:
    lower = sentence.lower().strip()
    if len(lower) < 20:
        return ["too_short_sentence"]
    if re.fullmatch(r"[\W\d\s]+", lower):
        return ["non_content_sentence"]
    if len(re.findall(r"https?://|www\.|doi(?:\.org|:)", lower)) >= 1 and len(lower) < 180:
        return ["metadata_sentence"]
    if re.match(r"^(table|figure|fig\.|source:)\b", lower):
        return ["caption_or_table_sentence"]
    if _SECTION_HEADING_RE.match(lower):
        return ["section_heading_only"]
    return []


def _search_texts(texts: list[str], model, index, records: list[dict], top_k: int) -> list[dict]:
    import numpy as np

    if not texts:
        return []
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )
    scores_matrix, indices_matrix = index.search(embeddings.astype(np.float32), top_k)
    searches: list[dict] = []
    for scores, indices in zip(scores_matrix, indices_matrix):
        top_matches = []
        for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
            if idx < 0:
                continue
            record = records[idx]
            matched_text = record["text"]
            top_matches.append({
                "rank": rank,
                "embedding_id": record["embedding_id"],
                "parent_id": record["parent_id"],
                "score": round(float(score), 4),
                "category": record["category"],
                "knowledge_type": record["knowledge_type"],
                "matched_fact": (
                    matched_text[:250] + "..."
                    if len(matched_text) > 250
                    else matched_text
                ),
                "source": record["source"],
            })
        searches.append({
            "best_score": top_matches[0]["score"] if top_matches else 0.0,
            "top_matches": top_matches,
        })
    return searches


def _anchor_groups(anchors: list[dict], max_anchor_gap: int, merge_nearby: bool) -> list[list[dict]]:
    if not anchors:
        return []
    if not merge_nearby:
        return [[anchor] for anchor in anchors]

    groups: list[list[dict]] = [[anchors[0]]]
    for anchor in anchors[1:]:
        previous = groups[-1][-1]
        if anchor["sentence"]["index"] - previous["sentence"]["index"] <= max_anchor_gap:
            groups[-1].append(anchor)
        else:
            groups.append([anchor])
    return groups


def progressive_screen_chunks(
    chunks: list[dict],
    model,
    index,
    records: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Progressively filter paragraphs into anchor/context evidence candidates."""
    started = time.perf_counter()
    metrics = {
        "filter_type": "progressive_anchor_context",
        "paragraph_triage_threshold": config.paragraph_triage_threshold,
        "sentence_anchor_threshold": config.sentence_anchor_threshold,
        "input_paragraphs": len(chunks),
        "paragraphs_rejected_junk": 0,
        "paragraphs_embedded": 0,
        "paragraphs_below_triage_threshold": 0,
        "paragraphs_sent_to_sentence_filter": 0,
        "sentences_detected": 0,
        "sentences_embedded": 0,
        "sentences_skipped_noise": 0,
        "anchor_sentences_found": 0,
        "candidate_mini_chunks_created": 0,
        "rejected_chunks": 0,
        "average_paragraph_score": 0,
        "average_anchor_score": 0,
        "estimated_original_text_chars": sum(len(_raw_text(chunk)) for chunk in chunks),
        "estimated_candidate_text_chars": 0,
        "estimated_text_reduction_ratio": 0,
        "runtime_seconds": 0,
    }
    candidates: list[dict] = []
    rejected: list[dict] = []
    paragraph_scores: list[float] = []
    anchor_scores: list[float] = []

    paragraph_ready: list[dict] = []
    for chunk in chunks:
        checks = _junk_checks(_raw_text(chunk))
        if checks:
            metrics["paragraphs_rejected_junk"] += 1
            rejected.append(_rejected_record(chunk, _junk_reason(checks), checks))
        else:
            paragraph_ready.append(chunk)

    paragraph_results = screen_chunks(paragraph_ready, model, index, records, config.top_k)
    metrics["paragraphs_embedded"] = len(paragraph_results)

    for chunk, paragraph_result in zip(paragraph_ready, paragraph_results):
        paragraph_score = float(paragraph_result["best_score"])
        paragraph_scores.append(paragraph_score)
        if paragraph_score < config.paragraph_triage_threshold:
            metrics["paragraphs_below_triage_threshold"] += 1
            rejected.append(_rejected_record(
                chunk,
                "Below paragraph triage threshold",
                ["low_paragraph_relevance"],
                details={
                    "paragraph_best_score": round(paragraph_score, 4),
                    "paragraph_threshold": config.paragraph_triage_threshold,
                },
            ))
            continue

        metrics["paragraphs_sent_to_sentence_filter"] += 1
        sentences = _split_sentences(_raw_text(chunk))
        metrics["sentences_detected"] += len(sentences)
        sentence_inputs = []
        sentence_records = []
        for sentence in sentences:
            if _sentence_noise_checks(sentence["text"]):
                metrics["sentences_skipped_noise"] += 1
                continue
            sentence_inputs.append(sentence["text"])
            sentence_records.append(sentence)

        sentence_results = _search_texts(sentence_inputs, model, index, records, config.top_k)
        metrics["sentences_embedded"] += len(sentence_results)

        anchors = []
        for sentence, sentence_result in zip(sentence_records, sentence_results):
            score = float(sentence_result["best_score"])
            if score >= config.sentence_anchor_threshold:
                anchors.append({
                    "sentence": sentence,
                    "best_score": score,
                    "top_matches": sentence_result["top_matches"],
                })
                anchor_scores.append(score)

        metrics["anchor_sentences_found"] += len(anchors)
        if not anchors:
            rejected.append(_rejected_record(
                chunk,
                "No sentence exceeded anchor threshold",
                ["no_anchor_sentence"],
                details={
                    "paragraph_best_score": round(paragraph_score, 4),
                    "sentence_anchor_threshold": config.sentence_anchor_threshold,
                },
            ))
            continue

        sentence_by_index = {sentence["index"]: sentence for sentence in sentences}
        for group_number, group in enumerate(
            _anchor_groups(anchors, config.max_anchor_gap, config.merge_nearby_anchors),
            start=1,
        ):
            anchor_indices = {item["sentence"]["index"] for item in group}
            context_indices: set[int] = set()
            for anchor_index in anchor_indices:
                for offset in range(-config.context_window, config.context_window + 1):
                    target_index = anchor_index + offset
                    if target_index in sentence_by_index:
                        context_indices.add(target_index)

            ordered_context = [sentence_by_index[i] for i in sorted(context_indices)]
            ordered_anchors = [sentence_by_index[i] for i in sorted(anchor_indices)]
            non_anchor_context = [
                sentence["id"]
                for sentence in ordered_context
                if sentence["index"] not in anchor_indices
            ]
            best_anchor = max(group, key=lambda item: item["best_score"])
            context_text = " ".join(sentence["text"] for sentence in ordered_context)
            candidate = {
                "status": "candidate",
                "filter_type": "progressive_anchor_context",
                "source_chunk_id": chunk.get("chunk_id", "unknown"),
                "candidate_id": f"{chunk.get('chunk_id', 'chunk')}::cand{group_number:03d}",
                "source_document": chunk.get("source_document") or chunk.get("source_file", "unknown"),
                "page": chunk.get("page", "page not available"),
                "file_type": chunk.get("file_type", "unknown"),
                "paragraph_screen": {
                    "best_score": round(paragraph_score, 4),
                    "threshold": config.paragraph_triage_threshold,
                    "top_matches": paragraph_result["top_matches"],
                },
                "anchor_sentence_ids": [sentence["id"] for sentence in ordered_anchors],
                "context_sentence_ids": non_anchor_context,
                "anchor_text": " ".join(sentence["text"] for sentence in ordered_anchors),
                "context_text": context_text,
                "best_anchor_score": round(float(best_anchor["best_score"]), 4),
                "anchor_top_matches": best_anchor["top_matches"],
                "notes": [],
            }
            candidates.append(candidate)
            metrics["estimated_candidate_text_chars"] += len(context_text)

    metrics["candidate_mini_chunks_created"] = len(candidates)
    metrics["rejected_chunks"] = len(rejected)
    metrics["average_paragraph_score"] = (
        round(sum(paragraph_scores) / len(paragraph_scores), 4)
        if paragraph_scores else 0
    )
    metrics["average_anchor_score"] = (
        round(sum(anchor_scores) / len(anchor_scores), 4)
        if anchor_scores else 0
    )
    original_chars = metrics["estimated_original_text_chars"]
    candidate_chars = metrics["estimated_candidate_text_chars"]
    metrics["estimated_text_reduction_ratio"] = (
        round(1 - (candidate_chars / original_chars), 4)
        if original_chars else 0
    )
    metrics["runtime_seconds"] = round(time.perf_counter() - started, 4)
    return candidates, rejected, metrics


def build_summary(
    results: list[dict],
    top_k: int,
    min_relevance: str = "possible",
) -> dict:
    counts = {"high": 0, "possible": 0, "low": 0}
    for result in results:
        counts[result["probable_relevance"]] += 1
    return {
        "total_chunks": len(results),
        "high_relevance": counts["high"],
        "possible_relevance": counts["possible"],
        "low_relevance": counts["low"],
        "passed_to_extraction": sum(
            1
            for result in results
            if relevance_passes(result["probable_relevance"], min_relevance)
        ),
        "rejected_before_extraction": sum(
            1
            for result in results
            if not relevance_passes(result["probable_relevance"], min_relevance)
        ),
        "model": MODEL_NAME,
        "top_k": top_k,
        "thresholds": THRESHOLDS,
        "min_relevance_for_extraction": min_relevance,
    }


def screen_chunks_for_pipeline(
    chunks: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], dict]:
    """Load model/index and screen chunks for use inside run_pipeline()."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from exc

    try:
        import faiss  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("faiss-cpu is not installed. Run: pip install faiss-cpu") from exc

    model = SentenceTransformer(MODEL_NAME)
    dataset = load_dataset(config.dataset_path)
    records = build_embedding_records(dataset)
    index, records = get_or_build_index(
        records,
        model,
        config.index_path,
        config.records_path,
    )
    results = screen_chunks(chunks, model, index, records, config.top_k)
    return results, build_summary(results, config.top_k, config.min_relevance)


def progressive_screen_chunks_for_pipeline(
    chunks: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Load model/index and run progressive anchor/context screening."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from exc

    try:
        import faiss  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("faiss-cpu is not installed. Run: pip install faiss-cpu") from exc

    model = SentenceTransformer(MODEL_NAME)
    dataset = load_dataset(config.dataset_path)
    records = build_embedding_records(dataset)
    index, records = get_or_build_index(
        records,
        model,
        config.index_path,
        config.records_path,
    )
    return progressive_screen_chunks(chunks, model, index, records, config)


# ---------------------------------------------------------------------------
# Separated stage functions: paragraph triage, sentence windowing, comparison
# ---------------------------------------------------------------------------

def _load_model_and_index(config: EmbeddingScreenConfig):
    """Load sentence transformer model and FAISS index."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is not installed. Run: pip install sentence-transformers"
        ) from exc
    try:
        import faiss  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("faiss-cpu is not installed. Run: pip install faiss-cpu") from exc

    model = SentenceTransformer(MODEL_NAME)
    dataset = load_dataset(config.dataset_path)
    records = build_embedding_records(dataset)
    index, records = get_or_build_index(records, model, config.index_path, config.records_path)
    return model, index, records


def screen_paragraphs(
    chunks: list[dict],
    model,
    index,
    records: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Paragraph-level triage: junk check + embedding + threshold.

    Returns (accepted_paragraphs, rejected, metrics).
    Each accepted paragraph carries a paragraph_screen dict for downstream stages.
    """
    metrics: dict = {
        "stage": "embedding_screen",
        "paragraph_triage_threshold": config.paragraph_triage_threshold,
        "input_paragraphs": len(chunks),
        "paragraphs_rejected_junk": 0,
        "paragraphs_embedded": 0,
        "paragraphs_below_triage_threshold": 0,
        "paragraphs_accepted": 0,
        "average_paragraph_score": 0.0,
    }
    accepted: list[dict] = []
    rejected: list[dict] = []
    scores: list[float] = []

    ready: list[dict] = []
    for chunk in chunks:
        checks = _junk_checks(_raw_text(chunk))
        if checks:
            metrics["paragraphs_rejected_junk"] += 1
            rejected.append(_rejected_record(chunk, _junk_reason(checks), checks))
        else:
            ready.append(chunk)

    results = screen_chunks(ready, model, index, records, config.top_k)
    metrics["paragraphs_embedded"] = len(results)

    for chunk, result in zip(ready, results):
        score = float(result["best_score"])
        scores.append(score)
        if score < config.paragraph_triage_threshold:
            metrics["paragraphs_below_triage_threshold"] += 1
            rejected.append(_rejected_record(
                chunk,
                "Below paragraph triage threshold",
                ["low_paragraph_relevance"],
                details={
                    "paragraph_best_score": round(score, 4),
                    "paragraph_threshold": config.paragraph_triage_threshold,
                },
            ))
        else:
            metrics["paragraphs_accepted"] += 1
            accepted.append({
                **chunk,
                "paragraph_screen": {
                    "best_score": round(score, 4),
                    "threshold": config.paragraph_triage_threshold,
                    "top_matches": result["top_matches"],
                },
            })

    metrics["average_paragraph_score"] = (
        round(sum(scores) / len(scores), 4) if scores else 0.0
    )
    return accepted, rejected, metrics


def create_sentence_candidates(
    accepted_paragraphs: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Create one sentence-window candidate per usable sentence (no embedding comparison).

    Each sentence becomes a candidate; context window is attached but no relevance
    scoring is performed here. Quality filtering only rejects structurally unusable
    sentences (empty, too short, metadata, headings).

    Returns (candidates, quality_rejected, metrics).
    """
    metrics: dict = {
        "stage": "anchor_context",
        "context_window": config.context_window,
        "input_paragraphs": len(accepted_paragraphs),
        "sentences_detected": 0,
        "sentences_rejected_noise": 0,
        "candidates_created": 0,
    }
    candidates: list[dict] = []
    quality_rejected: list[dict] = []

    for paragraph in accepted_paragraphs:
        sentences = _split_sentences(_raw_text(paragraph))
        metrics["sentences_detected"] += len(sentences)
        sentence_by_index = {s["index"]: s for s in sentences}

        for sentence in sentences:
            checks = _sentence_noise_checks(sentence["text"])
            if checks:
                metrics["sentences_rejected_noise"] += 1
                chunk_id = paragraph.get("chunk_id", "unknown")
                quality_rejected.append({
                    "status": "rejected",
                    "stage": "anchor_context",
                    "reason": "Sentence failed quality check",
                    "failed_checks": checks,
                    "source_chunk_id": chunk_id,
                    "candidate_id": f"{chunk_id}::{sentence['id']}",
                    "source_document": paragraph.get("source_document", "unknown"),
                    "page": paragraph.get("page", "page not available"),
                    "anchor_text": sentence["text"],
                })
                continue

            anchor_index = sentence["index"]
            context_indices: set[int] = set()
            for offset in range(-config.context_window, config.context_window + 1):
                target = anchor_index + offset
                if target in sentence_by_index:
                    context_indices.add(target)

            ordered_context = [sentence_by_index[i] for i in sorted(context_indices)]
            context_sentence_ids = [
                s["id"] for s in ordered_context if s["index"] != anchor_index
            ]
            context_text = " ".join(s["text"] for s in ordered_context)
            chunk_id = paragraph.get("chunk_id", "unknown")
            candidates.append({
                "status": "candidate",
                "stage": "anchor_context",
                "source_chunk_id": chunk_id,
                "candidate_id": f"{chunk_id}::{sentence['id']}",
                "source_document": paragraph.get("source_document", "unknown"),
                "page": paragraph.get("page", "page not available"),
                "file_type": paragraph.get("file_type", "unknown"),
                "anchor_sentence_id": sentence["id"],
                "anchor_text": sentence["text"],
                "context_sentence_ids": context_sentence_ids,
                "context_text": context_text,
                "context_window": config.context_window,
                "paragraph_screen": paragraph.get("paragraph_screen", {}),
            })

    metrics["candidates_created"] = len(candidates)
    return candidates, quality_rejected, metrics


def compare_sentence_candidates(
    candidates: list[dict],
    model,
    index,
    records: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Embed each candidate's anchor_text and compare against the manual dataset.

    Returns (accepted_with_comparison, rejected, metrics).
    Accepted candidates receive a comparison dict with score, hints, and top matches.
    """
    threshold = config.sentence_anchor_threshold
    metrics: dict = {
        "stage": "candidate_comparison",
        "sentence_relevance_threshold": threshold,
        "input_candidates": len(candidates),
        "candidates_accepted": 0,
        "candidates_rejected": 0,
        "average_anchor_score": 0.0,
    }
    accepted: list[dict] = []
    rejected: list[dict] = []
    scores: list[float] = []

    if not candidates:
        return accepted, rejected, metrics

    anchor_texts = [c["anchor_text"] for c in candidates]
    results = _search_texts(anchor_texts, model, index, records, config.top_k)

    for candidate, result in zip(candidates, results):
        score = float(result["best_score"])
        scores.append(score)
        top_matches = result["top_matches"]

        if score < threshold:
            metrics["candidates_rejected"] += 1
            rejected.append({
                "status": "rejected",
                "stage": "candidate_comparison",
                "reason": "Below sentence relevance threshold",
                "failed_checks": ["low_sentence_relevance"],
                "candidate_id": candidate["candidate_id"],
                "source_document": candidate["source_document"],
                "page": candidate["page"],
                "anchor_text": candidate["anchor_text"],
                "best_score": round(score, 4),
                "threshold": threshold,
            })
        else:
            metrics["candidates_accepted"] += 1
            best_match = top_matches[0] if top_matches else {}
            confidence_hint = "high" if score >= 0.70 else "possible"
            accepted.append({
                **candidate,
                "status": "candidate",
                "stage": "candidate_comparison",
                "comparison": {
                    "best_score": round(score, 4),
                    "threshold": threshold,
                    "best_manual_parent_id": best_match.get("parent_id", ""),
                    "suggested_category": best_match.get("category", ""),
                    "suggested_knowledge_type": best_match.get("knowledge_type", ""),
                    "confidence_hint": confidence_hint,
                    "top_matches": top_matches,
                },
            })

    metrics["average_anchor_score"] = (
        round(sum(scores) / len(scores), 4) if scores else 0.0
    )
    return accepted, rejected, metrics


def screen_paragraphs_for_pipeline(
    chunks: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Load model/index and run paragraph-level triage for use in run_pipeline()."""
    model, index, records = _load_model_and_index(config)
    return screen_paragraphs(chunks, model, index, records, config)


def compare_sentence_candidates_for_pipeline(
    candidates: list[dict],
    config: EmbeddingScreenConfig,
) -> tuple[list[dict], list[dict], dict]:
    """Load model/index and compare sentence candidates for use in run_pipeline()."""
    model, index, records = _load_model_and_index(config)
    return compare_sentence_candidates(candidates, model, index, records, config)
