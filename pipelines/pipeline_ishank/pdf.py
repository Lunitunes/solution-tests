import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from extract_text import extract_text_from_pdf
from extract_entries import extract_from_paragraphs

# ── Keywords that indicate sections to SKIP ───────────────────────────────
SKIP_SECTION_KEYWORDS = [
    "abstract", "introduction", "literature review",
    "methodology", "methods", "study area", "data collection",
    "sampling", "questionnaire", "objectives", "background",
    "acknowledgement", "references", "bibliography", "conclusion",
    "acknowledgments", "cited", "et al"
]

# ── Keywords that indicate sections to KEEP ───────────────────────────────
KEEP_SECTION_KEYWORDS = [
    "results", "discussion", "findings", "observation",
    "impact", "adaptation", "response", "perception",
    "knowledge", "practice", "traditional", "indigenous",
    "agriculture", "farming", "cultivation", "harvesting",
    "agroforestry", "homestead", "forest", "land use"
]

def is_section_header(text):
    return len(text.split()) < 10 and any(
        keyword in text.lower()
        for keyword in SKIP_SECTION_KEYWORDS + KEEP_SECTION_KEYWORDS
    )

def filter_relevant_paragraphs(paragraphs):
    filtered = []
    in_relevant_section = False
    for para in paragraphs:
        para_lower = para.lower().strip()

        if any(signal in para_lower for signal in [
            "et al.", "doi:", "http", "pp.", "vol.", "issn",
            "university press", "dhaka:", "bangladesh.", "limited, dhaka"
        ]):
            continue

        if is_section_header(para):
            if any(keyword in para_lower for keyword in KEEP_SECTION_KEYWORDS):
                in_relevant_section = True
                print(f"  → Entering section: {para[:60]}")
                continue
            elif any(keyword in para_lower for keyword in SKIP_SECTION_KEYWORDS):
                in_relevant_section = False
                print(f"  → Skipping section: {para[:60]}")
                continue

        if in_relevant_section and len(para.split()) > 20:
            filtered.append(para)

    return filtered


def main():

    # ── CONFIG ────────────────────────────────────────
    PDF_PATH = "papers/uddin.pdf"
    SOURCE_CITATION = "Uddin MS, Ahmed R, Khan MFK, Khan MASA, Rahman MS (2017), Traditional farming system of Garo tribe in Netrokona district of Bangladesh. Journal of Agroforestry and Environment, 1(1): 43-53"
    SOURCE_LOCATION = "Durgapur, Netrokona, Bangladesh"
    # ─────────────────────────────────────────────────

    if not os.path.exists(PDF_PATH):
        print(f"ERROR: PDF not found at {PDF_PATH}")
        return

    import requests
    try:
        requests.get("http://localhost:11434", timeout=5)
        print("Ollama is running")
    except:
        print("ERROR: Ollama is not running.")
        return

    print("=" * 50)
    print("CLIMATE KNOWLEDGE EXTRACTION PIPELINE")
    print("Mode: PDF")
    print("=" * 50)
    print(f"PDF:      {PDF_PATH}")
    print(f"Source:   {SOURCE_CITATION[:60]}...")
    print(f"Location: {SOURCE_LOCATION}")
    print("=" * 50)

    print("\nStep 1: Extracting text from PDF...")
    all_paragraphs = extract_text_from_pdf(PDF_PATH)
    print(f"Total paragraphs found: {len(all_paragraphs)}")

    print("\nStep 2: Filtering to results and discussion sections only...")
    relevant_paragraphs = filter_relevant_paragraphs(all_paragraphs)
    print(f"Relevant paragraphs after filtering: {len(relevant_paragraphs)}")

    if not relevant_paragraphs:
        print("\nWARNING: No relevant paragraphs found after filtering.")
        print("Falling back to all paragraphs...")
        relevant_paragraphs = all_paragraphs

    print(f"\nStep 3: Extracting climate knowledge from {len(relevant_paragraphs)} paragraphs...")
    print("This may take several minutes...\n")

    new_entries = extract_from_paragraphs(
        paragraphs=relevant_paragraphs,
        source_citation=SOURCE_CITATION,
        source_location=SOURCE_LOCATION
    )

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    if new_entries:
        print(f"Total new entries extracted: {len(new_entries)}\n")
        for entry in new_entries:
            conf = entry['confidence_level']
            facts = entry.get('semantic_facts', [])
            first_fact = facts[0][:60] if facts else "no fact"
            print(f"  {entry['id']} | {conf:6} | {entry['category']:22} | {first_fact}...")
    else:
        print("  No new entries extracted.")


if __name__ == "__main__":
    main()