"""Load .txt and .pdf input files into chunks with source metadata."""

import re
from collections import Counter
from pathlib import Path

from .chunker import chunk_text

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None  # type: ignore

# Matches lines that contain only a page number, e.g. "3", "- 3 -", "– 12 –"
_PAGE_NUM_PATTERN = re.compile(r'^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$')


def _detect_repeated_lines(
    pages_text: list[str],
    min_pages: int = 2,
    max_line_len: int = 120,
) -> frozenset[str]:
    """Find likely PDF headers and footers repeated across pages."""
    line_counts: Counter = Counter()
    for text in pages_text:
        lines_seen_on_page: set[str] = set()
        for raw_line in text.splitlines():
            normalized_line = raw_line.strip().lower()
            if normalized_line and normalized_line not in lines_seen_on_page:
                line_counts[normalized_line] += 1
                lines_seen_on_page.add(normalized_line)
    return frozenset(
        line for line, page_count in line_counts.items()
        if page_count >= min_pages and len(line) <= max_line_len
    )


def _clean_page_text(text: str, remove_lines: frozenset[str]) -> str:
    """Remove repeated header/footer lines and standalone page-number lines from a page."""
    kept_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append(line)
            continue
        if stripped.lower() in remove_lines:
            continue
        if _PAGE_NUM_PATTERN.match(stripped):
            continue
        kept_lines.append(line)
    return '\n'.join(kept_lines)


def ingest_file(path: Path) -> tuple[list[dict], list[dict], str]:
    """
    Returns (chunks, warnings, source_document).

    Each chunk includes text, source document, page, file type, and chunk metadata.
    Each warning: {source_document, page, warning}
    """
    source_document = path.name
    suffix = path.suffix.lower()

    if suffix == ".txt":
        return _ingest_txt(path, source_document)
    if suffix == ".pdf":
        return _ingest_pdf(path, source_document)

    return [], [{
        "source_document": source_document,
        "page": "not applicable",
        "warning": "Unsupported file type skipped",
    }], source_document


def _ingest_txt(path: Path, source_document: str) -> tuple[list[dict], list[dict], str]:
    text = path.read_text(encoding="utf-8")
    text_chunks = chunk_text(text)
    chunks = [
        {
            **chunk,
            "chunk_id": f"{source_document}:pNA:c{chunk_number:04d}",
            "source_document": source_document,
            "page": "page not available",
            "file_type": "txt",
        }
        for chunk_number, chunk in enumerate(text_chunks)
    ]
    return chunks, [], source_document


def _ingest_pdf(path: Path, source_document: str) -> tuple[list[dict], list[dict], str]:
    chunks: list[dict] = []
    ingestion_warnings: list[dict] = []

    if PdfReader is None:
        ingestion_warnings.append({
            "source_document": source_document,
            "page": "not available",
            "warning": "pypdf is not installed — PDF ingestion unavailable",
        })
        return chunks, ingestion_warnings, source_document

    try:
        reader = PdfReader(str(path))
    except Exception:
        ingestion_warnings.append({
            "source_document": source_document,
            "page": "not available",
            "warning": "PDF could not be opened",
        })
        return chunks, ingestion_warnings, source_document

    # Collect all page texts before chunking so repeated lines can be detected
    page_texts: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        page_texts.append((page_num, page_text))

    # Detect repeated header/footer lines that appear across multiple pages
    pages_with_text = [text for _, text in page_texts if text.strip()]
    repeated_lines = (
        _detect_repeated_lines(pages_with_text)
        if len(pages_with_text) >= 2 else frozenset()
    )

    for page_num, page_text in page_texts:
        if not page_text.strip():
            ingestion_warnings.append({
                "source_document": source_document,
                "page": str(page_num),
                "warning": "No extractable text found on page",
            })
            continue

        cleaned_text = _clean_page_text(page_text, repeated_lines)

        if not cleaned_text.strip():
            ingestion_warnings.append({
                "source_document": source_document,
                "page": str(page_num),
                "warning": "No extractable text found on page after cleaning",
            })
            continue

        for page_chunk_number, chunk in enumerate(chunk_text(cleaned_text, pdf_mode=True)):
            chunks.append({
                **chunk,
                "chunk_id": f"{source_document}:p{page_num}:c{page_chunk_number:04d}",
                "source_document": source_document,
                "page": str(page_num),
                "file_type": "pdf",
            })

    return chunks, ingestion_warnings, source_document
