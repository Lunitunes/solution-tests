#!/usr/bin/env python3
"""Benchmark entry point for Ishank's PDF pipeline.

This wrapper keeps the original extraction functions intact, but gives the
benchmark harness a standard input/output contract:

  --input-dir   directory containing benchmark source PDFs
  --output-dir  directory where raw JSON outputs should be written
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_DIR = Path(__file__).resolve().parent
SRC_DIR = PIPELINE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

DEFAULT_SOURCE_CITATION = (
    "Benchmark input dataset. Citation not supplied by benchmark wrapper."
)
DEFAULT_SOURCE_LOCATION = "Not specified"


def safe_stem(path: Path) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in path.stem).strip("_") or "document"


def run_one_pdf(pdf_path: Path, output_dir: Path, source_citation: str, source_location: str) -> dict:
    from extract_text import extract_text_from_pdf
    from extract_entries import extract_from_paragraphs
    from pdf import filter_relevant_paragraphs

    print("=" * 50)
    print("CLIMATE KNOWLEDGE EXTRACTION PIPELINE")
    print("Mode: BENCHMARK PDF")
    print("=" * 50)
    print(f"PDF:      {pdf_path}")
    print(f"Source:   {source_citation[:80]}...")
    print(f"Location: {source_location}")
    print("=" * 50)

    all_paragraphs = extract_text_from_pdf(str(pdf_path))
    print(f"Total paragraphs found: {len(all_paragraphs)}")

    relevant_paragraphs = filter_relevant_paragraphs(all_paragraphs)
    print(f"Relevant paragraphs after filtering: {len(relevant_paragraphs)}")

    if not relevant_paragraphs:
        print("WARNING: No relevant paragraphs found after filtering. Falling back to all paragraphs.")
        relevant_paragraphs = all_paragraphs

    dataset_path = output_dir / f"{safe_stem(pdf_path)}_working_dataset.json"
    entries = extract_from_paragraphs(
        paragraphs=relevant_paragraphs,
        source_citation=source_citation,
        source_location=source_location,
        dataset_path=str(dataset_path)
    )

    raw_output_path = output_dir / f"{safe_stem(pdf_path)}_entries.json"
    raw_output_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote raw entries to: {raw_output_path}")

    return {
        "source_file": pdf_path.name,
        "paragraphs_found": len(all_paragraphs),
        "paragraphs_processed": len(relevant_paragraphs),
        "entries": len(entries),
        "output_file": raw_output_path.name
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Ishank's pipeline over benchmark input PDFs.")
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-citation", default=DEFAULT_SOURCE_CITATION)
    parser.add_argument("--source-location", default=DEFAULT_SOURCE_LOCATION)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(args.input_dir.glob("*.pdf"))
    skipped = sorted(path.name for path in args.input_dir.iterdir() if path.is_file() and path.suffix.lower() != ".pdf")

    summaries = []
    for pdf_path in pdf_files:
        summaries.append(run_one_pdf(pdf_path, args.output_dir, args.source_citation, args.source_location))

    (args.output_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "total_pdf_files": len(pdf_files),
                "skipped_non_pdf_files": skipped,
                "runs": summaries
            },
            indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )

    print(f"Processed {len(pdf_files)} PDF file(s).")
    if skipped:
        print(f"Skipped non-PDF input files: {', '.join(skipped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
