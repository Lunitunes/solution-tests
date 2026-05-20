import json
import os
import re
from datetime import datetime
from pipelines.pipeline_gayanuka.pdf_reader import read_pdf, split_into_paragraphs
from pipelines.pipeline_gayanuka.paragraph_filter import filter_paragraphs
from pipelines.pipeline_gayanuka.llm_extractor import extract_entries, extract_citation_with_llm
from pipelines.pipeline_gayanuka.validator import validate_all_entries
from pipelines.pipeline_gayanuka.config import EXISTING_DATASET, OUTPUT_FOLDER


def make_id_prefix(paper_name):
    """Create a compact, stable ID prefix from the source PDF name."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", paper_name).strip("-").upper()
    parts = [part for part in cleaned.split("-") if part]
    if not parts:
        return "DOC"
    if parts[0].isdigit() and len(parts) > 1:
        return "-".join([parts[0], parts[1][:12]])
    return "-".join(parts[:2])[:24].strip("-") or "DOC"


def prefix_entry_ids(entries, paper_name):
    """Namespace generated IDs by source PDF to avoid cross-document collisions."""
    prefix = make_id_prefix(paper_name)
    for index, entry in enumerate(entries, start=1):
        entry["id"] = f"{prefix}-{index:03d}"
    return entries


def save_results(approved, flagged, paper_name):
    """Save approved and flagged entries to output folder"""
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if approved:
        approved_file = os.path.join(OUTPUT_FOLDER, f"approved_{paper_name}_{timestamp}.json")
        with open(approved_file, "w", encoding="utf-8") as f:
            json.dump(approved, f, indent=2, ensure_ascii=False)
        print(f"Approved entries saved to: {approved_file}")

    if flagged:
        flagged_file = os.path.join(OUTPUT_FOLDER, f"flagged_{paper_name}_{timestamp}.json")
        with open(flagged_file, "w", encoding="utf-8") as f:
            json.dump(flagged, f, indent=2, ensure_ascii=False)
        print(f"Flagged entries saved to: {flagged_file}")


def add_to_dataset(approved_entries):
    """Add approved entries to main dataset"""
    if not approved_entries:
        return

    with open(EXISTING_DATASET, "r", encoding="utf-8") as f:
        existing = json.load(f)

    existing.extend(approved_entries)

    with open(EXISTING_DATASET, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"Added {len(approved_entries)} entries to dataset")
    print(f"Dataset now has {len(existing)} total entries")


def run(pdf_path, paper_citation=None):
    """Run the full extraction pipeline"""

    paper_name = os.path.basename(pdf_path).replace(".pdf", "")

    print("\n" + "=" * 50)
    print("MANDI/GARO KNOWLEDGE EXTRACTION PIPELINE")
    print("=" * 50)
    print(f"Paper: {paper_name}")
    print("=" * 50 + "\n")

    # Step 1 - Read PDF
    pages = read_pdf(pdf_path)

    # Step 2 - Auto-extract citation if not provided
    if not paper_citation:
        print("Auto-extracting citation from first page...")
        first_page_text = pages[0]["text"]
        paper_citation = extract_citation_with_llm(first_page_text)
        # Strip JSON formatting if returned as JSON
        try:
            citation_data = json.loads(paper_citation)
            authors = citation_data.get("authors", "Unknown")
            year = citation_data.get("year", "")
            title = citation_data.get("title", "")
            journal = citation_data.get("journal", "")
            paper_citation = f"{authors} ({year}). {title}. {journal}."
        except Exception:
            pass  # Use raw string if not valid JSON

    print(f"Citation: {paper_citation}\n")

    # Step 3 - Split into paragraphs
    paragraphs = split_into_paragraphs(pages)

    # Step 4 - Filter paragraphs
    filtered = filter_paragraphs(paragraphs)

    if not filtered:
        print("No relevant paragraphs found. Pipeline stopped.")
        return

    # Step 5 - Extract with LLaMA 3 (batched)
    new_entries = extract_entries(filtered, paper_citation)

    if not new_entries:
        print("No entries extracted. Pipeline stopped.")
        return

    # Use source-specific IDs before validation and saving so entries from
    # different PDFs do not all look like MK-NEW-1, MK-NEW-2, etc.
    new_entries = prefix_entry_ids(new_entries, paper_name)

    # Step 6 - Validate entries
    approved, flagged, duplicates = validate_all_entries(new_entries)

    # Step 7 - Always save to output folder
    save_results(approved, flagged, paper_name)

    # Step 8 - Ask to add to main dataset
    if approved:
        add_approved = input(f"\nAdd {len(approved)} approved entries to dataset? (yes/no): ")
        if add_approved.strip().lower() == "yes":
            add_to_dataset(approved)

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETE")
    print(f"New entries extracted: {len(new_entries)}")
    print(f"Approved: {len(approved)}")
    print(f"Flagged for review: {len(flagged)}")
    print(f"Duplicates removed: {len(duplicates)}")
    print("=" * 50)


if __name__ == "__main__":
    PDF_PATH = r"C:\Users\asus\PycharmProjects\Mandi\paper\uddin.pdf"
    CITATION = None  # Set to None to auto-extract, or provide manually e.g. "Rahman & Alam (2016)..."

    run(PDF_PATH, CITATION)
