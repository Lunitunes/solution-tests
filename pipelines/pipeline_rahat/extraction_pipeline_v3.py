"""
========================================================
AUTOMATED KNOWLEDGE EXTRACTION PIPELINE v3
Project 86 — Mandi/Garo Climate Knowledge Preservation
========================================================
USAGE:
    # Test on Chapter 4 only (pages 56-75)
    python extraction_pipeline_v3.py --pdf papers/dey2004.pdf.pdf --output output/extracted.json \
        --source-citation "Dey, S. (2004)..." --start-page 56 --end-page 75

    # Full paper
    python extraction_pipeline_v3.py --pdf papers/dey2004.pdf.pdf --output output/extracted.json \
        --source-citation "Dey, S. (2004)..."
"""

import json
import re
import argparse
import requests
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    print("ERROR: Run: python -m pip install pdfplumber")
    exit(1)

# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "nuextract"

VALID_CATEGORIES = [
    "Rain Prediction", "Soil Assessment", "Crop Timing",
    "Flood Response", "Drought Response", "Plant Use",
    "Seasonal Observation", "Farming Adaptation"
]

VALID_KNOWLEDGE_TYPES = [
    "Traditional environmental observations",
    "Seasonal forecasting practices",
    "Agricultural adaptation strategies",
    "Local indicators of climate variability"
]

BANNED_KEYWORDS = ["mandi", "garo", "modhupur", "garos", "mandies"]

STRIP_LINES = [
    "dhaka university institutional repository",
    "institutional repository",
]

SKIP_SECTIONS = [
    "literature review", "methodology", "methods", "data collection",
    "theoretical framework", "references", "bibliography",
    "acknowledgement", "acknowledgment", "limitations", "future work",
    "ethical", "funding", "conflict of interest",
    "list of tables", "list of figures", "table of contents",
    "questionnaire", "appendix 1", "appendix 2"
]

# ============================================================
# SCHEMA TEMPLATE
# ============================================================

MG_SCHEMA = {
    "semantic_facts": [
        "First sentence copied verbatim from the text",
        "Second sentence copied verbatim from the text"
    ],
    "location": "Modhupur, Tangail, Bangladesh",
    "knowledge_type": "Traditional environmental observations",
    "category": "Seasonal Observation",
    "exceptions": "not_applicable",
    "confidence_level": "Medium",
    "confidence_note": "Single observation from field survey 2003.",
    "keywords": ["term1", "term2", "term3"]
}

EXTRACTION_INSTRUCTION = """Extract structured knowledge from this text about the Mandi/Garo indigenous community.

STRICT RULES:
1. semantic_facts: Copy EXACT sentences from the TEXT. Do NOT invent or paraphrase.
2. knowledge_type: Choose ONLY one: Traditional environmental observations | Seasonal forecasting practices | Agricultural adaptation strategies | Local indicators of climate variability
3. category: Choose ONLY one: Rain Prediction | Soil Assessment | Crop Timing | Flood Response | Drought Response | Plant Use | Seasonal Observation | Farming Adaptation
4. exceptions: One sentence — is this practice extinct or endangered? If not mentioned write: not_applicable
5. confidence_level: Write exactly one of: High | Medium | Low
6. confidence_note: One sentence explaining confidence based on evidence in text.
7. keywords: 3-5 specific terms. NEVER use: mandi, garo, modhupur, garos, mandies

TEXT:
"""

# ============================================================
# PASS 1 — PDF EXTRACTION AND FILTERING
# ============================================================

def clean_text(text: str) -> str:
    """Remove repository headers and clean up page text."""
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        s = line.strip()
        sl = s.lower()
        if any(p in sl for p in STRIP_LINES):
            continue
        if re.match(r'^\d{1,3}$', s):
            continue
        cleaned.append(line)
    return '\n'.join(cleaned).strip()


def is_junk_page(text: str) -> bool:
    """Detect junk pages — TOC, bibliography, questionnaire, maps, captions."""
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return True

    junk = 0
    for line in lines:
        if re.search(r'\d+[°\'"]\d+', line):          # map coordinates
            junk += 1
        if re.match(r'^[\w\s,]+\s+\d{1,3}-?\d{0,3}$', line) and len(line) < 70:
            junk += 1                                  # TOC line
        if re.match(r'^\d{1,2}[\.\)]\s+[A-Z]', line): # bibliography
            junk += 1
        if '□' in line or '■' in line or '✓' in line: # questionnaire
            junk += 1
        if len(line.split()) <= 3:                     # caption/header
            junk += 1

    return (junk / len(lines)) > 0.45


def get_thesis_page(raw_text: str) -> int | None:
    """Detect thesis page number from chapter footer or standalone number."""
    lines = raw_text.strip().split('\n')
    for line in reversed(lines[-4:]):
        line = line.strip()
        # Match chapter footer pattern: "Chapter X: ... 56"
        m = re.search(r'(?:chapter|appendix|bibliography).*?(\d{1,3})\s*$', line.lower())
        if m:
            n = int(m.group(1))
            if 1 <= n <= 200:
                return n
        # Standalone page number
        if re.match(r'^\d{1,3}$', line):
            n = int(line)
            if 1 <= n <= 200:
                return n
    return None


def extract_paragraphs_from_pdf(pdf_path: str,
                                 start_page: int = None,
                                 end_page: int = None) -> list[dict]:
    """Pass 1a: Extract paragraphs from PDF within optional page range."""
    paragraphs = []
    print(f"\nStep 1: Extracting text from PDF...")
    if start_page and end_page:
        print(f"  Thesis page range: {start_page} to {end_page}")

    with pdfplumber.open(pdf_path) as pdf:
        print(f"  Total PDF pages: {len(pdf.pages)}")

        for page_num, page in enumerate(pdf.pages, 1):
            raw = page.extract_text()
            if not raw:
                continue

            # Detect thesis page number
            thesis_page = get_thesis_page(raw)

            # Apply page range filter
            if start_page and end_page and thesis_page:
                if thesis_page < start_page or thesis_page > end_page:
                    continue

            cleaned = clean_text(raw)
            if not cleaned:
                continue

            # Skip junk pages
            if is_junk_page(cleaned):
                continue

            # Split into chunks
            chunks = [c.strip() for c in cleaned.split('\n\n') if c.strip()]
            if not chunks:
                chunks = [cleaned]

            for chunk in chunks:
                if len(chunk.split()) < 40:
                    continue
                paragraphs.append({
                    "text": chunk,
                    "page": thesis_page or page_num
                })

    print(f"  Paragraphs extracted: {len(paragraphs)}")
    return paragraphs


def is_skip_section(text: str) -> bool:
    """Check if paragraph is from a section to skip."""
    tl = text.lower()[:200]
    return any(s in tl for s in SKIP_SECTIONS)


def has_knowledge_signals(text: str) -> bool:
    """Check for Mandi/Garo tacit knowledge signals."""
    tl = text.lower()

    community = ["garo", "mandi", "indigenous", "traditional",
                 "female", "women", "elder", "jumia", "adivasi"]

    knowledge = ["cultivat", "harvest", "collect", "seed", "medicin",
                 "fuel", "fodder", "fish", "wild", "jum", "fallow",
                 "forest product", "jungle", "sal", "bamboo", "fuelwood",
                 "kitchen garden", "shifting", "seasonal", "rain", "crop"]

    return (any(t in tl for t in community) and
            any(t in tl for t in knowledge))


def filter_paragraphs(paragraphs: list[dict]) -> list[dict]:
    """Pass 1b: Filter to relevant paragraphs."""
    print(f"\nStep 2: Filtering {len(paragraphs)} paragraphs...")
    relevant = []
    s_section = s_signal = 0

    for para in paragraphs:
        t = para["text"]
        if is_skip_section(t):
            s_section += 1
            continue
        if not has_knowledge_signals(t):
            s_signal += 1
            continue
        relevant.append(para)

    print(f"  Skipped (section): {s_section}")
    print(f"  Skipped (no signal): {s_signal}")
    print(f"  Relevant: {len(relevant)}")
    return relevant


# ============================================================
# PASS 2 — NUEXTRACT EXTRACTION
# ============================================================

def call_nuextract(text: str, schema: dict) -> dict | None:
    """Call NuExtract via Ollama."""
    template = json.dumps(schema, indent=2)
    prompt = f"""<|input|>
### Template:
{template}

### Text:
{EXTRACTION_INSTRUCTION}
{text}

<|output|>"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 800}
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        out = r.json().get("response", "").strip()
        if "<|output|>" in out:
            out = out.split("<|output|>")[-1].strip()
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            m = re.search(r'\{.*\}', out, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group())
                except json.JSONDecodeError:
                    pass
        return None
    except requests.exceptions.ConnectionError:
        print("  ERROR: Ollama not running. Run: ollama serve")
        return None
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def is_empty(extracted: dict) -> bool:
    """Check if extraction is empty or placeholder."""
    if not extracted:
        return True
    facts = extracted.get("semantic_facts", [])
    if not facts:
        return True
    placeholder = ["first sentence", "second sentence", "copied verbatim"]
    real_facts = [f for f in facts
                  if isinstance(f, str) and len(f) > 15
                  and not any(p in f.lower() for p in placeholder)]
    return len(real_facts) == 0


def build_entry(extracted: dict, paragraph_text: str,
                source_citation: str, page: int, location: str) -> dict:
    """Build entry in correct field order. raw_text always = actual paragraph."""

    # Fix confidence_note placeholder
    cn = extracted.get("confidence_note", "")
    if not cn or any(p in cn.lower() for p in ["one sentence", "explaining why"]):
        cn = f"Confidence assigned as {extracted.get('confidence_level','Medium')} based on field observation in source."

    # Fix exceptions
    exc = extracted.get("exceptions", "not_applicable")
    if not exc or len(str(exc).strip()) < 5:
        exc = "not_applicable"

    # Clean keywords
    kws = extracted.get("keywords", [])
    if isinstance(kws, list):
        kws = [k for k in kws if isinstance(k, str)
               and k.lower() not in BANNED_KEYWORDS and len(k) > 2]

    return {
        "id": "PENDING",
        "raw_text": paragraph_text,
        "semantic_facts": extracted.get("semantic_facts", []),
        "location": extracted.get("location") or location,
        "knowledge_type": extracted.get("knowledge_type", "Traditional environmental observations"),
        "category": extracted.get("category", "Seasonal Observation"),
        "exceptions": exc,
        "confidence_level": extracted.get("confidence_level", "Medium"),
        "confidence_note": cn,
        "source": {"citation": source_citation, "page": str(page)},
        "keywords": kws
    }


def extract_entries(paragraphs: list[dict], source_citation: str,
                    location: str) -> list[dict]:
    """Pass 2: Extract with NuExtract."""
    print(f"\nStep 3: Extracting {len(paragraphs)} paragraphs with NuExtract...")
    entries = []
    skipped = 0

    for i, para in enumerate(paragraphs, 1):
        text = para["text"]
        page = para["page"]
        print(f"  [{i}/{len(paragraphs)}] p{page}: {text[:50]}...")

        extracted = call_nuextract(text, MG_SCHEMA)

        if is_empty(extracted):
            print(f"    → SKIP")
            skipped += 1
            continue

        entry = build_entry(extracted, text, source_citation, page, location)
        entries.append(entry)
        print(f"    → {entry['category']} | {entry['confidence_level']}")

    print(f"\n  Extracted: {len(entries)} | Skipped: {skipped}")
    return entries


# ============================================================
# PASS 3 — SCHEMA VERIFIER
# ============================================================

def verify_entry(entry: dict) -> tuple[bool, list[str]]:
    issues = []
    raw = entry.get("raw_text", "")
    facts = entry.get("semantic_facts", [])
    exc = entry.get("exceptions", "")
    cl = entry.get("confidence_level", "")
    cn = entry.get("confidence_note", "")
    cat = entry.get("category", "")
    kt = entry.get("knowledge_type", "")
    kws = entry.get("keywords", [])
    src = entry.get("source", {})

    if not raw or len(raw) < 50:
        issues.append("FAIL 1: raw_text too short")

    if not isinstance(facts, list) or len(facts) == 0:
        issues.append("FAIL 2: semantic_facts empty")

    if isinstance(facts, list) and raw:
        rl = raw.lower()
        for j, f in enumerate(facts):
            if not isinstance(f, str) or len(f) < 10:
                issues.append(f"FAIL 3: fact[{j}] too short")
                continue
            words = [w.lower() for w in f.split() if len(w) > 4]
            if words:
                ratio = sum(1 for w in words if w in rl) / len(words)
                if ratio < 0.35:
                    issues.append(f"WARN 3: fact[{j}] low overlap ({ratio:.0%}): '{f[:50]}'")

    if isinstance(exc, list):
        issues.append("FAIL 4: exceptions must be string not array")
    elif not isinstance(exc, str) or len(exc) < 5:
        issues.append("FAIL 4: exceptions missing")

    if isinstance(exc, str):
        for dep in ["no exceptions documented", "not_stated_in_source", "n/a"]:
            if dep in exc.lower():
                issues.append("FAIL 5: deprecated exception phrase")

    if cl not in ["High", "Medium", "Low"]:
        issues.append(f"FAIL 7: confidence_level '{cl}' invalid")

    if not cn or any(p in cn.lower() for p in ["one sentence explaining", "based on evidence in the text"]):
        issues.append("FAIL 8: confidence_note is placeholder")

    if cat not in VALID_CATEGORIES:
        issues.append(f"FAIL 9: category '{cat}' invalid")

    if kt not in VALID_KNOWLEDGE_TYPES:
        issues.append(f"FAIL 10: knowledge_type '{kt}' invalid")

    if isinstance(kws, list):
        for kw in kws:
            if isinstance(kw, str) and kw.lower() in BANNED_KEYWORDS:
                issues.append(f"FAIL 11: keyword '{kw}' banned")

    if isinstance(src, dict) and "location" in src:
        issues.append("FAIL 12: location inside source")

    for field in ["raw_text","semantic_facts","location","knowledge_type",
                  "category","exceptions","confidence_level","confidence_note",
                  "source","keywords"]:
        if field not in entry:
            issues.append(f"FAIL 13: '{field}' missing")

    return not any(i.startswith("FAIL") for i in issues), issues


def assign_ids(entries: list[dict], existing_dataset: str = None) -> list[dict]:
    start = 28
    if existing_dataset and Path(existing_dataset).exists():
        try:
            with open(existing_dataset, encoding="utf-8") as f:
                ex = json.load(f)
            for e in ex:
                m = re.search(r'(\d+)$', e.get("id", ""))
                if m:
                    start = max(start, int(m.group(1)) + 1)
        except Exception:
            pass
    for i, e in enumerate(entries):
        e["id"] = f"MG-{str(start + i).zfill(3)}"
    return entries


def verify_all(entries: list[dict]) -> tuple[list[dict], list[dict]]:
    print(f"\nStep 4: Verifying {len(entries)} entries...")
    valid, flagged = [], []
    for i, e in enumerate(entries):
        ok, issues = verify_entry(e)
        if ok:
            valid.append(e)
            warns = [x for x in issues if x.startswith("WARN")]
            suffix = f" ({len(warns)} warning(s))" if warns else ""
            print(f"  [{i+1}] PASS{suffix}: p{e['source']['page']} — {e['category']}")
        else:
            e["_verification_issues"] = issues
            flagged.append(e)
            fails = [x for x in issues if x.startswith("FAIL")]
            print(f"  [{i+1}] FLAGGED ({len(fails)} failures): p{e['source']['page']}")
            for f in fails:
                print(f"    {f}")
    return valid, flagged


# ============================================================
# MAIN PIPELINE
# ============================================================

def run_pipeline(pdf_path, output_path, source_citation, location,
                 existing_dataset=None, start_page=None, end_page=None):

    print("=" * 60)
    print("MANDI EXTRACTION PIPELINE v3")
    print("=" * 60)
    print(f"PDF:      {pdf_path}")
    print(f"Source:   {source_citation[:60]}...")
    if start_page:
        print(f"Pages:    {start_page} to {end_page}")
    print("=" * 60)

    try:
        requests.get("http://localhost:11434", timeout=3)
    except requests.exceptions.ConnectionError:
        print("ERROR: Ollama not running. Run: ollama serve")
        return

    all_para = extract_paragraphs_from_pdf(pdf_path, start_page, end_page)
    relevant = filter_paragraphs(all_para)

    if not relevant:
        print("WARNING: No relevant paragraphs found.")
        return

    raw_entries = extract_entries(relevant, source_citation, location)

    if not raw_entries:
        print("WARNING: No entries extracted.")
        return

    valid, flagged = verify_all(raw_entries)
    valid = assign_ids(valid, existing_dataset)

    for i, e in enumerate(flagged):
        e["id"] = f"FLAGGED-{str(i+1).zfill(3)}"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    valid_path = output_path.replace(".json", "_valid.json")
    flagged_path = output_path.replace(".json", "_flagged.json")

    with open(valid_path, "w", encoding="utf-8") as f:
        json.dump(valid, f, indent=2, ensure_ascii=False)
    if flagged:
        with open(flagged_path, "w", encoding="utf-8") as f:
            json.dump(flagged, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Paragraphs extracted: {len(all_para)}")
    print(f"After filtering:      {len(relevant)}")
    print(f"Entries extracted:    {len(raw_entries)}")
    print(f"Valid:                {len(valid)} → {valid_path}")
    print(f"Flagged:              {len(flagged)} → {flagged_path}")
    print("=" * 60)

    if valid:
        print("\nValid entries:")
        for e in valid:
            f0 = e.get("semantic_facts", [""])[0][:55] if e.get("semantic_facts") else ""
            print(f"  {e['id']} | {e.get('confidence_level','?'):6} | {e.get('category','?'):25} | {f0}...")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Mandi Extraction Pipeline v3")
    p.add_argument("--pdf", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source-citation", default="Unknown source.")
    p.add_argument("--location", default="Modhupur, Tangail, Bangladesh")
    p.add_argument("--existing-dataset", default=None)
    p.add_argument("--start-page", type=int, default=None,
                   help="Start thesis page number (as printed in document)")
    p.add_argument("--end-page", type=int, default=None,
                   help="End thesis page number (as printed in document)")
    args = p.parse_args()

    run_pipeline(
        pdf_path=args.pdf,
        output_path=args.output,
        source_citation=args.source_citation,
        location=args.location,
        existing_dataset=args.existing_dataset,
        start_page=args.start_page,
        end_page=args.end_page
    )
