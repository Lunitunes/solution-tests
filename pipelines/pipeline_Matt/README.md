# Mandi/Garo Climate Knowledge Extraction Pipeline

Extracts climate-related Indigenous knowledge entries from plain-text or PDF source documents about the Mandi/Garo community in Bangladesh.

## Requirements

- Python 3.9+
- pypdf>=4.0 (PDF text extraction)
- pytest (for tests only)

```bash
pip install -r requirements.txt
```

## Extraction Usage

Guided mode:

```bash
python run.py
```

This prompts for an input `.txt` or `.pdf`, suggests an output directory, confirms
the settings, and prints the key output files after the run. By default, outputs
go to `output/<document-name>-output-<run-number>/`.

Run on a `.pdf` file:

```bash
python run.py data/input/document.pdf
```

When `--output-dir` is omitted, the runner creates the next available numbered
folder for that document, such as `output/document-output-1/`.

Run on a `.txt` file:

```bash
python run.py path/to/source.txt
```

Optional — specify a different output directory:

```bash
python run.py data/input/document.pdf --output-dir results/document-review
```

By default, structurally valid chunks are screened with the transformer/FAISS
grounding set before mock extraction. Chunks labelled `low` similarity are
written to `rejected_chunks.json` with `low_embedding_relevance`. Chunks labelled
`possible` or `high` continue into extraction.

Use a stricter transformer pass:

```bash
python run.py data/input/document.pdf --embedding-min-relevance high
```

Skip transformer screening for a fast/debug run:

```bash
python run.py data/input/document.pdf --no-embedding-filter
```

## Embedding relevance screening

Embedding screening runs by default during extraction, or separately for
inspection. It compares incoming chunks against
`data/combined_fixed_dataset.json`, which is the canonical grounding dataset.
The FAISS index and vector metadata are generated cache files stored under
`data/indexes/`.

Non-interactive screening:

```bash
python scripts/screen_chunks_by_embedding.py \
  --chunks path/to/incoming_chunks.json \
  --dataset data/combined_fixed_dataset.json \
  --index data/indexes/combined_fixed_dataset.faiss \
  --records data/indexes/combined_fixed_dataset_records.json
```

Interactive screening:

```bash
python scripts/interactive_screen.py
```

## PDF input

Place PDF files in `data/input/` (or any path you pass to the CLI).

- Text is extracted page-by-page using pypdf.
- Page numbers are preserved and attached to each chunk and accepted entry (`source.page`).
- If a page contains no extractable text, a warning is recorded in `ingestion_warnings.json` and the page is skipped.
- Scanned or image-only PDFs are not supported. Text cannot be extracted from image pages; those pages are recorded as warnings.
- If a PDF cannot be opened at all, a single warning is recorded and the file is skipped without crashing.

`.txt` files continue to work as before. Source page is recorded as `"page not available"` for text files.

## Test Inputs

Use real or test PDFs from `data/input/` for local smoke testing. Files in
`data/input/` are ignored by Git so private source documents do not get
committed.

The unit tests create their own temporary text and mocked PDF inputs, so the
repo does not need tracked sample extraction documents.

Real source documents are expected to be noisy, indirect, and inconsistent.

A useful pipeline should extract candidate entries while cheaply removing obvious non-content sections such as references, bibliography, acknowledgements, author metadata, and unreadable text. Research methodology is not hard-rejected because it can contain useful context such as location, study villages, and attribution. Broader relevance screening is handled separately from this structural prefilter.

## Output files

All outputs are written to `output/` (or the directory you specify):

| File | Contents |
|------|----------|
| `accepted_entries.json` | Validated knowledge entries |
| `rejected_chunks.json` | Chunks that failed prefilter or validation, with raw text for auditing |
| `validation_errors.json` | Schema errors for any invalid entries |
| `duplicate_candidates.json` | Entry pairs with Jaccard similarity ≥ 0.7 |
| `extraction_report.md` | Human-readable summary |
| `ingestion_warnings.json` | Warnings for empty pages, unreadable PDFs, or unsupported file types |
| `chunks_debug.json` | All chunks before filtering — for inspecting chunk quality |
| `embedding_screening_results.json` | Transformer/FAISS screening results, omitted only with `--no-embedding-filter` |
| `embedding_screening_summary.json` | Transformer/FAISS screening counts and settings, omitted only with `--no-embedding-filter` |
| `performance_report.json` | Runtime, memory, CPU, and stage timing metrics for the run |

Generated output files under `output/` are local run artifacts and are ignored by
Git.

Each run also writes stage-by-stage debug folders:

| Folder | Purpose |
|--------|---------|
| `01_ingestion/` | All chunks created from the source document and ingestion warnings |
| `02_structural_prefilter/` | Chunks accepted/rejected by the cheap structural filter |
| `03_embedding_screen/` | Chunks accepted/rejected by transformer/FAISS screening, or a skipped-stage summary |
| `04_extraction/` | Chunks sent into extraction and the entries produced before validation |
| `05_validation/` | Valid entries, validation errors, and validation-stage rejects |
| `06_deduplication/` | Entries checked for duplicate candidates and the duplicate report |
| `07_reports/` | Final accepted/rejected files, extraction report, and performance report |

Use these folders when debugging quality. For example, if a useful chunk is
missing from `accepted_entries.json`, check the numbered folders in order to see
whether it was dropped by structural filtering, embedding screening, validation,
or only flagged later as a duplicate candidate.

## Performance tracking

Every pipeline run writes `performance_report.json` to the output directory. The file records:

- **`run_id`** — timestamp-based identifier for the run
- **`total_runtime_seconds`** — wall-clock time from start to finish
- **`peak_memory_mb`** — peak RSS memory in MB (requires `psutil`; `null` if not installed)
- **`average_cpu_percent`** — average CPU usage sampled at stage boundaries (requires `psutil`; `null` if not installed)
- **`input_files`, `pdf_files`, `txt_files`** — input file counts
- **`chunks_created`, `accepted_entries`, `rejected_chunks`, `validation_errors`, `ingestion_warnings`** — pipeline output counts
- **`embedding_filter_enabled`, `embedding_screened_chunks`, `embedding_rejected_chunks`** — transformer filter status and counts
- **`stage_timings`** — per-stage wall-clock seconds for ingestion, prefilter, optional embedding screening, extraction, validation, deduplication, and reporting

`chunking_seconds` is always `0` because chunking is performed inside `ingest_file` and cannot be separated without refactoring the ingestion layer. Chunking time is included in `ingestion_seconds`.

Performance tracking is enabled by default and adds negligible overhead. It requires `psutil` for memory and CPU metrics. If `psutil` is not installed, timing still works; only `peak_memory_mb` and `average_cpu_percent` are recorded as `null`.

Token and cost tracking are not included in this iteration because the pipeline uses a mock extractor rather than a real LLM API.

## Running tests

```bash
pytest
```

## Architecture

```
run.py                              CLI entry point and guided extraction runner
src/
  ingestion.py                      Load .txt or .pdf files into chunks with page metadata
  chunker.py                        Split text into paragraph chunks; PDF mode normalises line breaks
  prefilter.py                      Structural noise filter for non-content sections
  embedding_screen.py               Transformer/FAISS relevance screening against grounding data
  extractor.py                      Mock LLM — assigns structured fields via heuristics
  validator.py                      Schema validation against allowed types/categories
  duplicate.py                      Jaccard similarity duplicate detection
  pipeline.py                       Orchestrates all stages, writes output files
scripts/
  screen_chunks_by_embedding.py     Non-interactive embedding relevance screening
  interactive_screen.py             Guided embedding relevance screening runner
data/
  combined_fixed_dataset.json       Canonical grounding dataset for screening
  indexes/                          Generated FAISS indexes and vector metadata
  input/                            Place PDF files here
```

## How chunking works

Text is split on double newlines (`\n\n`) into paragraph-level chunks. Chunks shorter than 30 characters are discarded.

For PDF-derived text, single newlines (visual line breaks from the PDF layout) are first collapsed into spaces so that broken lines within a paragraph are joined before splitting. This reduces fragmented chunks from PDF extraction.

Each chunk records a `chunk_type` of `paragraph` or `heading`. Standalone headings (short single-line text without sentence-ending punctuation) are labelled as `heading`. They pass through the pipeline but are typically rejected by the prefilter for lacking enough substance.

Chunking is not perfect. PDF layout artefacts, column text, footnotes, and tables may produce noisy or oddly split chunks. The debug file (see below) is the right tool for inspecting chunk quality.

Scanned or image-only PDFs are not supported. Text cannot be extracted from image pages; those pages are recorded as warnings in `ingestion_warnings.json`.

## chunks_debug.json

Before any filtering or extraction, the pipeline writes `chunks_debug.json` to the output directory. This file records every chunk produced by ingestion, including chunks that are later rejected.

Each entry includes:

```json
{
  "chunk_id": "document.pdf:p3:c0004",
  "source_document": "document.pdf",
  "page": "3",
  "file_type": "pdf",
  "chunk_type": "paragraph",
  "raw_text": "...",
  "char_count": 312
}
```

Use this file to check whether problems come from PDF extraction, chunking, the prefilter, or extraction. For `.txt` files, `page` is recorded as `"page not available"`.

## Mock LLM mode

`extractor.py` simulates LLM extraction using keyword heuristics. It assigns `knowledge_type`, `category`, `confidence_level`, and the observe-and-respond fields without calling an external API. Replace `extract_entry()` with a real LLM call in a later iteration.

## Rejected chunk schema

Rejected chunks are written to `rejected_chunks.json`. Each entry includes the raw text so the rejection decision can be verified.

```json
{
  "status": "rejected",
  "reason": "References section / bibliographic material",
  "failed_checks": ["references_section"],
  "chunk_id": "document.txt:pNA:c0003",
  "source_document": "document.txt",
  "page": "page not available",
  "file_type": "txt",
  "raw_text": "References BBS 1992. Bangladesh Census..."
}
```

For very long chunks, `raw_text` is replaced with `raw_text_preview` (truncated to 500 characters) and a `raw_text_truncated: true` flag.

Structural failed check labels: `references_section`, `bibliography_section`, `author_affiliation_or_metadata`, `acknowledgements_section`, `empty_or_unreadable_text`.

## Accepted entry schema

```json
{
  "id": "MK-CL-001",
  "raw_text": "...",
  "standardized_statement": "...",
  "location": "not documented in source",
  "knowledge_type": "Traditional environmental observations",
  "category": "Soil Assessment",
  "context_of_use": "...",
  "action_taken": ["Apply knowledge to farming decision"],
  "exceptions": ["May vary by location or year"],
  "confidence_level": "High — consistent with traditional practice reported across generations",
  "cultural_notes": "Cultural transmission not documented in source.",
  "source": {
    "citation": "document.txt",
    "page": "page not available",
    "location": "not documented in source"
  },
  "keywords": ["soil", "farming", "season", "observation"]
}
```

### Allowed knowledge types

- Traditional environmental observations
- Seasonal forecasting practices
- Agricultural adaptation strategies
- Local indicators of climate variability

### Allowed categories

- Rain Prediction, Soil Assessment, Crop Timing, Flood Response
- Drought Response, Plant Use, Seasonal Observation, Farming Adaptation
