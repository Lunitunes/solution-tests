#!/usr/bin/env python3
"""CLI entry point for the extraction pipeline."""

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

from src.embedding_screen import EmbeddingScreenConfig, RELEVANCE_ORDER
from src.pipeline import run_pipeline


def _ask(prompt: str, default: Optional[str] = None) -> str:
    """Prompt with an optional default."""
    suffix = f" [{default}]" if default else ""
    response = input(f"{prompt}{suffix}: ").strip()
    return response if response else (default or "")


def _ask_yes_no(prompt: str, default_yes: bool = True) -> bool:
    hint = "Y/n" if default_yes else "y/N"
    response = input(f"{prompt} [{hint}]: ").strip().lower()
    if not response:
        return default_yes
    return response in {"y", "yes"}


def _safe_output_name(input_path: Path) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", input_path.stem).strip("_")
    return safe_name or "document"


def _default_output_dir(input_path: Path, output_root: Path = Path("output")) -> str:
    """Return the next available numbered output directory for this document."""
    safe_name = _safe_output_name(input_path)
    run_number = 1
    while True:
        candidate = output_root / f"{safe_name}-output-{run_number}"
        if not candidate.exists():
            return str(candidate)
        run_number += 1


def _validate_input_path(raw_path: str) -> Path:
    input_path = Path(raw_path)
    if not input_path.exists():
        print(f"Error: file not found: {raw_path}", file=sys.stderr)
        sys.exit(1)
    if input_path.suffix.lower() not in (".txt", ".pdf"):
        print("Error: input must be a .txt or .pdf file", file=sys.stderr)
        sys.exit(1)
    return input_path


def _print_summary(summary: dict, output_dir: str) -> None:
    print(
        f"Done.  {summary['accepted']} accepted | "
        f"{summary['rejected']} rejected | "
        f"{summary['duplicates']} duplicate pair(s)"
    )
    if summary.get("embedding_screened"):
        print(
            f"Transformer screen: {summary['embedding_screened']} screened | "
            f"{summary['embedding_rejected']} rejected before extraction"
        )
    print(f"Outputs written to: {output_dir}/")
    print("Key files:")
    for name in (
        "accepted_entries.json",
        "rejected_chunks.json",
        "extraction_report.md",
        "performance_report.json",
        "chunks_debug.json",
    ):
        print(f"  - {Path(output_dir) / name}")


def _interactive_args() -> tuple[Path, str]:
    print("\n=== Mandi/Garo Knowledge Extraction ===\n")
    raw_input = _ask("Input document path (.txt or .pdf)")
    input_path = _validate_input_path(raw_input)
    output_dir = _ask("Output directory", _default_output_dir(input_path))

    print("\nReady to run:")
    print(f"  Input:      {input_path}")
    print(f"  Output dir: {output_dir}")
    print()
    if not _ask_yes_no("Run extraction?", default_yes=True):
        sys.exit("Aborted.")
    print()
    return input_path, output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract Mandi/Garo climate knowledge from .txt or .pdf files."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to a .txt or .pdf input file. Omit to use guided mode.",
    )
    parser.add_argument(
        "--output-dir",
        help=(
            "Directory for output files. Defaults to "
            "output/<document-name>-output-<run-number>/"
        ),
    )
    embedding_group = parser.add_mutually_exclusive_group()
    embedding_group.add_argument(
        "--embedding-filter",
        dest="embedding_filter",
        action="store_true",
        default=True,
        help=(
            "Screen structurally valid chunks with transformer+FAISS before "
            "extraction. This is enabled by default."
        ),
    )
    embedding_group.add_argument(
        "--no-embedding-filter",
        dest="embedding_filter",
        action="store_false",
        help="Skip transformer screening and run the structural prefilter only.",
    )
    parser.add_argument(
        "--embedding-dataset",
        default="data/combined_fixed_dataset.json",
        help="Grounding dataset for transformer screening.",
    )
    parser.add_argument(
        "--embedding-index",
        default="data/indexes/combined_fixed_dataset.faiss",
        help="FAISS index path for transformer screening.",
    )
    parser.add_argument(
        "--embedding-records",
        default="data/indexes/combined_fixed_dataset_records.json",
        help="Embedding record cache path for transformer screening.",
    )
    parser.add_argument(
        "--embedding-top-k",
        type=int,
        default=5,
        help="Number of grounding-set matches to keep per chunk.",
    )
    parser.add_argument(
        "--embedding-min-relevance",
        choices=list(RELEVANCE_ORDER),
        default="possible",
        help="Minimum transformer relevance label allowed into extraction.",
    )
    parser.add_argument(
        "--extraction-mode",
        choices=["mock", "llm"],
        default=None,
        dest="extraction_mode",
        help=(
            "Extraction backend: 'mock' (default, keyword heuristics) or 'llm' "
            "(Ollama local endpoint). Can also be set via EXTRACTION_MODE env var."
        ),
    )
    parser.add_argument(
        "--max-llm-candidates",
        type=int,
        default=None,
        dest="max_llm_candidates",
        help=(
            "Limit the number of candidates processed by 06_llm_extraction in llm mode. "
            "Useful for testing on a subset. Has no effect in mock mode."
        ),
    )
    args = parser.parse_args()

    if args.input is None:
        input_path, output_dir = _interactive_args()
    else:
        input_path = _validate_input_path(args.input)
        output_dir = args.output_dir or _default_output_dir(input_path)

    if args.embedding_filter:
        embedding_config = EmbeddingScreenConfig(
            dataset_path=args.embedding_dataset,
            index_path=args.embedding_index,
            records_path=args.embedding_records,
            top_k=args.embedding_top_k,
            min_relevance=args.embedding_min_relevance,
        )
        summary = run_pipeline(
            str(input_path),
            output_dir,
            embedding_filter=True,
            embedding_config=embedding_config,
            extraction_mode=args.extraction_mode,
            max_llm_candidates=args.max_llm_candidates,
        )
    else:
        summary = run_pipeline(
            str(input_path),
            output_dir,
            extraction_mode=args.extraction_mode,
            max_llm_candidates=args.max_llm_candidates,
        )

    _print_summary(summary, output_dir)


if __name__ == "__main__":
    main()
