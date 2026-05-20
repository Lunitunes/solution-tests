#!/usr/bin/env python3
"""
Embedding-based relevance screening for incoming pipeline chunks.

This command remains useful for standalone inspection. The extraction pipeline
uses the same implementation when run with `--embedding-filter`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.embedding_screen import (
    MODEL_NAME,
    THRESHOLDS,
    build_embedding_records,
    build_summary,
    get_or_build_index,
    load_chunks,
    load_dataset,
    screen_chunks,
)


def write_json(data, path, label):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"{label} written to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Embedding-based relevance screening for incoming pipeline chunks."
    )
    parser.add_argument(
        "--chunks",
        required=True,
        help="Path to incoming chunks JSON file.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to combined fixed dataset JSON file.",
    )
    parser.add_argument(
        "--index",
        default="data/indexes/combined_fixed_dataset.faiss",
        help="Path to FAISS index file (built if missing).",
    )
    parser.add_argument(
        "--records",
        default="data/indexes/combined_fixed_dataset_records.json",
        help="Path to embedding records JSON (built if missing).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top dataset matches to return per chunk.",
    )
    parser.add_argument(
        "--out",
        default="output/relevance_screening_results.json",
        help="Path for the screening results output file.",
    )
    parser.add_argument(
        "--summary",
        default="output/relevance_screening_summary.json",
        help="Path for the summary output file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        from sentence_transformers import SentenceTransformer
        import faiss  # noqa: F401
    except ImportError as exc:
        sys.exit(
            "Error: embedding screening requires sentence-transformers and faiss-cpu.\n"
            "Run: pip install sentence-transformers faiss-cpu\n"
            f"Details: {exc}"
        )

    print("\n=== Embedding-Based Relevance Screening ===\n")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"\nLoading dataset: {args.dataset}")
    dataset = load_dataset(args.dataset)
    records = build_embedding_records(dataset)
    print(f"  {len(records)} embedding records prepared from {len(dataset)} dataset entries.")

    print("\nPreparing FAISS index...")
    index, records = get_or_build_index(records, model, args.index, args.records)
    print(f"  Index ready with {index.ntotal} vectors.")

    print(f"\nLoading incoming chunks: {args.chunks}")
    chunks = load_chunks(args.chunks)
    print(f"  {len(chunks)} chunks loaded.")

    print(f"\nScreening chunks (top_k={args.top_k})...")
    results = screen_chunks(chunks, model, index, records, args.top_k)

    print("\nWriting output files...")
    write_json(results, args.out, "Results")
    summary = build_summary(results, args.top_k)
    write_json(summary, args.summary, "Summary")

    print("\n--- Screening complete ---")
    print(f"  Total chunks : {summary['total_chunks']}")
    print(f"  High         : {summary['high_relevance']}")
    print(f"  Possible     : {summary['possible_relevance']}")
    print(f"  Low          : {summary['low_relevance']}")
    print()


if __name__ == "__main__":
    main()
