# pdf_reader.py
import fitz  # pymupdf
import re


def read_pdf(pdf_path):
    """Read PDF and return text page by page"""
    print(f"Reading: {pdf_path}")
    doc = fitz.open(pdf_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            pages.append({
                "page_num": page_num + 1,
                "text": text
            })

    print(f"Read {len(pages)} pages")
    return pages


def is_junk_line(line):
    """Filter out headers, page numbers, citations, and metadata lines"""
    line = line.strip()

    # Too short to be content
    if len(line) < 15:
        return True

    # Page number patterns like "3 of 25", "Page 3"
    if re.match(r"^\d+\s+of\s+\d+$", line):
        return True
    if re.match(r"^page\s+\d+", line, re.IGNORECASE):
        return True

    # Journal header lines like "Climate 2016, 4, 12"
    if re.match(r"^(climate|sustainability|mdpi|water|forests)\s+\d{4},?\s*\d+", line, re.IGNORECASE):
        return True

    # Lines that are mostly numbers or citations like "[27-29]"
    if re.match(r"^\[[\d\s,\-]+\]$", line):
        return True

    # Copyright / license lines
    if any(x in line.lower() for x in ["©", "copyright", "creative commons", "cc by", "doi:", "received:", "published:", "academic editor"]):
        return True

    return False


def clean_paragraph(text):
    """Clean a paragraph by removing junk lines and fixing spacing"""
    lines = text.split("\n")
    clean_lines = []

    for line in lines:
        if not is_junk_line(line):
            clean_lines.append(line.strip())

    # Rejoin and collapse extra whitespace
    paragraph = " ".join(clean_lines)
    paragraph = re.sub(r"\s+", " ", paragraph).strip()
    return paragraph


def split_into_paragraphs(pages):
    """Split pages into clean paragraphs"""
    paragraphs = []

    for page in pages:
        text = page["text"]

        # Try double newline first, fall back to single newline blocks
        chunks = text.split("\n\n")
        if len(chunks) <= 2:
            # PDF uses single newlines — split by sentence-ending patterns
            chunks = re.split(r"\n(?=[A-Z])", text)

        for chunk in chunks:
            cleaned = clean_paragraph(chunk)

            # Only keep if long enough and not pure junk
            if len(cleaned) > 120:
                paragraphs.append({
                    "page_num": page["page_num"],
                    "text": cleaned
                })

    print(f"Created {len(paragraphs)} paragraphs")
    return paragraphs