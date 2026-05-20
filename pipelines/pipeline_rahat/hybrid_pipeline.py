import json, re, argparse, requests
from pathlib import Path
import pdfplumber
import spacy
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
OLLAMA_URL = "http://localhost:11434/api/generate"
MISTRAL_MODEL = "mistral"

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
    "j. agrofor. environ",
    "journal of agroforestry",
    "issn",
    "dhaka university ins",
]

SKIP_SECTIONS = [
    "literature review", "methodology", "methods", "data collection",
    "theoretical framework", "references", "bibliography",
    "acknowledgement", "acknowledgment", "limitations", "future work",
    "ethical", "funding", "conflict of interest",
    "list of tables", "list of figures", "table of contents",
    "abbreviations", "glossary", "list of abbreviations",
    "questionnaire", "appendix 1", "appendix 2"
]

EXTINCTION_SIGNALS = [
    "banned", "ban on", "extinct", "disappeared", "no longer",
    "about to disappear", "facing extinction", "totally disappeared",
    "has been lost", "at risk", "endangered", "forbidden"
]

TACIT_SIGNALS = [
    "claimed", "recall", "remember", "observe", "know", "believe",
    "traditionally", "from time immemorial", "since olden days",
    "field survey", "field interview", "field observation"
]

SPECIFIC_SIGNALS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "kartik", "chaitra", "falgun", "wangala", "baishakh",
    "%", "km", "hectare", "kg", "respondent"
]

nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")
def is_bad_fact(fact: str) -> bool:
    if len(fact.split()) < 8:
        return True

    weird = sum(
        not (c.isalnum() or c.isspace() or c in ".,;:()%-'\"/")
        for c in fact
    )

    if weird / max(len(fact), 1) > 0.04:
        return True

    return False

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

    joined = '\n'.join(cleaned).strip()
    joined = re.sub(r'(\w)-\n(\w)', r'\1\2', joined)
    return joined

def split_into_atomic_facts(sentence: str) -> list[str]:
    """Break compound sentences into atomic facts where possible."""
    # Split on ". They" or ". The" patterns that indicate new facts
    parts = re.split(r'\.\s+(?=[A-Z])', sentence)
    # Only split if both parts are meaningful
    if len(parts) > 1:
        return [p.strip() + '.' for p in parts if len(p.split()) > 6]
    return [sentence]

def is_junk_page(text: str) -> bool:
    # Detect photo caption pages
    if re.search(r'\?[A-Z]\d+|[A-Z]~\s*w\s*:', text):
        return True
    # Detect appendix image pages
    if "appendix" in text.lower() and len(text.split()) < 60:
        return True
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


def is_researcher_analysis(text: str) -> bool:
    tl = text.lower()

    # Heavy citation pattern
    citations = re.findall(r'\([A-Z][a-z]+,?\s+\d{4}\)', text)
    if len(citations) >= 3:
        return True

    # Methodology and research process language
    methodology_signals = [
        "questionnaire survey", "reconnaissance survey",
        "study area", "selection of the study",
        "chapter 1", "chapter 2", "chapter 3",
        "literature review", "research methodology",
        "data collection", "semi-structured",
        "sample survey", "participatory observation",
        "hypothesis", "it is hypothesized",
        "objectives of this", "aims and objectives",
        "conclusion", "recommendation",
        "materials and methods", "study design", "data analysis",
        "statistical analysis", "survey instrument", "sampling method",
        "further research", "future studies"
    ]
    if any(s in tl for s in methodology_signals):
        return True

    # Social/cultural description with no action signals
    social_signals = [
        "matrilineal", "marriage", "funeral",
        "jewellery", "clothing", "dance", "festival",
        "origin", "tibeto-burman", "racial identity",
        "beauty parlor", "garment factory",
        "national park development", "rubber plantation project",
        "case study", "age:", "occupation:",
        "children :", "profession:"
    ]
    social_count = sum(1 for s in social_signals if s in tl)
    if social_count >= 2:
        return True

    # Statistics/deforestation analysis
    stat_signals = [
        "population census", "population pressure",
        "deforestation rate", "forest coverage",
        "per year", "total number of",
        "encroachment", "contributing factor",
        "it is calculated", "satellite image",
        "landless", "pesticide", "hormone",
        "according to gain", "according to khaleque",
        "according to burling", "according to playfair",
        "government policy", "non-governmental",
        "development programme", "foreign aid",
        "world bank", "asian development bank"
    ]
    stat_count = sum(1 for s in stat_signals if s in tl)
    if stat_count >= 2:
        return True

    # No community action verbs present
    action_signals = [
        "females collect", "females preserve", "females use",
        "females know", "females took", "females went",
        "they collect", "they preserve", "they know",
        "they use", "they grow", "they harvest",
        "they apply", "claimed", "field survey shows",
        "field observation shows", "from time immemorial"
    ]
    has_action = any(s in tl for s in action_signals)
    if stat_count >= 1 and not has_action:
        return True

    return False

def is_skip_section(text: str) -> bool:
    """Check if paragraph is from a section to skip."""
    tl = text.lower()[:200]
    return any(s in tl for s in SKIP_SECTIONS)


def is_two_column_page(page) -> bool:
    words = page.extract_words()
    if not words:
        return False
    width = page.width
    mid = width / 2

    # Check for gap in the centre - real two-column pages have no words in the gutter
    centre_words = sum(1 for w in words if mid - 30 < w['x0'] < mid + 30)
    if centre_words > 5:
        # Words exist in the centre zone - this is single column
        return False

    left_words = sum(1 for w in words if w['x0'] < mid - 30)
    right_words = sum(1 for w in words if w['x0'] > mid + 30)

    if left_words < 20 or right_words < 20:
        return False

    ratio = right_words / max(left_words, 1)
    return ratio > 0.4 and ratio < 2.5

def extract_two_column_page(page) -> str:
    bbox = page.bbox  # (x0, top, x1, bottom)
    mid = (bbox[2] - bbox[0]) / 2
    left = page.within_bbox((bbox[0], bbox[1], bbox[0] + mid, bbox[3]))
    right = page.within_bbox((bbox[0] + mid, bbox[1], bbox[2], bbox[3]))
    return (left.extract_text() or "") + "\n" + (right.extract_text() or "")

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
            if is_two_column_page(page):
                raw = extract_two_column_page(page)
            else:
                raw = page.extract_text()
            if not raw:
                continue

            # Detect thesis page number
            thesis_page = get_thesis_page(raw)

            # Apply page range filter
            if start_page and end_page:
                if thesis_page is None or thesis_page < start_page or thesis_page > end_page:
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
    s_section = s_signal = s_analysis = 0

    for para in paragraphs:
        t = para["text"]
        if is_skip_section(t):
            s_section += 1
            continue
        if is_researcher_analysis(t):
            s_analysis += 1
            continue
        if not has_knowledge_signals(t):
            s_signal += 1
            continue
        relevant.append(para)

    print(f"  Skipped (section):   {s_section}")
    print(f"  Skipped (analysis):  {s_analysis}")
    print(f"  Skipped (no signal): {s_signal}")
    print(f"  Relevant: {len(relevant)}")
    return relevant
def score_sentence(sentence: str, paragraph: str) -> float:
    """Score a sentence by tacit knowledge relevance. Higher = better."""
    score = 0.0
    sl = sentence.lower()
    # Penalise table/figure/footer/caption text
    if re.search(r'\b(table|figure|source:|chapter)\b', sl):
        score -= 3.0

    # Penalise table-column style text
    if len(re.findall(r'\b[A-Z]\b', sentence)) > 3:
        score -= 2.0

    # Penalise OCR/footer garbage
    if re.search(r'interwoven|relationship|retatior|infer|chapter 4', sl):
        score -= 3.0

    # Reward tacit knowledge attribution
    for signal in TACIT_SIGNALS:
        if signal in sl:
            score += 2.0

    # Reward specific quantified observations
    for signal in SPECIFIC_SIGNALS:
        if signal in sl:
            score += 1.5

    # Reward A.chik terms (capital letters mid-word pattern)
    achik_terms = re.findall(r'\b[A-Z][a-z]+\.[a-z]+\b', sentence)
    score += len(achik_terms) * 2.0

    # Reward named species, plants, tools
    doc = nlp(sentence)
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT", "GPE", "LOC"]:
            score += 0.5

    # Penalise very short sentences
    if len(sentence.split()) < 8:
        score -= 1.0

    # Penalise sentences that are just headers or numbers
    if re.match(r'^[\d\s\.\-]+$', sentence.strip()):
        score -= 5.0

    return score


def extract_best_sentences(paragraph: str, n: int = 3) -> list[str]:
    doc = nlp(paragraph)

    sentences = [
        sent.text.strip()
        for sent in doc.sents
        if len(sent.text.strip()) > 15
    ]

    sentences = [
        s for s in sentences
        if not re.search(r'\b(table|figure|source|chapter)\b', s.lower())
    ]

    if not sentences:
        return []

    scored = [(s, score_sentence(s, paragraph)) for s in sentences]
    scored.sort(key=lambda x: x[1], reverse=True)

    top_sentences = [s for s, _ in scored[:n]]
    atomic = []
    for s in top_sentences:
        atomic.extend(split_into_atomic_facts(s))
    cleaned_atomic = []
    for fact in atomic[:5]:
        fact = re.sub(r'\n', ' ', fact)
        fact = re.sub(r'\s+', ' ', fact).strip()
        if not is_bad_fact(fact):
            cleaned_atomic.append(fact)
    return cleaned_atomic

def classify_category(paragraph: str) -> str:
    text = paragraph.lower()
    if any(t in text for t in ["chaitra", "fuel wood", "fuelwood",
                               "sal leaves", "fuel collection"]):
        return "Seasonal Observation"
    if any(t in text for t in ["baid", "aquatic", "shell", "crab"]):
        return "Plant Use"
    if any(t in text for t in ["medicinal", "kabiraj", "herbal",
                               "ailment", "cure"]):
        return "Plant Use"
    if any(t in text for t in ["rainfall", "rains heavily", "predict rain", "rain prediction"]):
        return "Rain Prediction"
    if "jum cultivation" in text:
        return "Farming Adaptation"

    if "seed preservation" in text:
        return "Farming Adaptation"

    if "medicinal" in text:
        return "Plant Use"

    if any(t in text for t in ["agroforestry", "homestead", "home garden",
                               "agrosilvipastoral"]):
        return "Farming Adaptation"
    if any(t in text for t in ["harvest", "maturity", "ripening",
                               "planting season"]):
        return "Crop Timing"
    if any(t in text for t in ["acidic soil", "soil ph", "soil fertility",
                               "fertilizer application"]):
        return "Soil Assessment"

    try:
        context = f"Indigenous Mandi/Garo community knowledge: {paragraph[:400]}"

        result = classifier(
            context,
            candidate_labels=VALID_CATEGORIES,
            hypothesis_template="This text describes {}."
        )
        return result["labels"][0]
    except Exception:
        return "Seasonal Observation"


def classify_knowledge_type(paragraph: str) -> str:
    """Classify knowledge type using zero-shot classification."""
    try:
        result = classifier(
            paragraph[:512],
            candidate_labels=VALID_KNOWLEDGE_TYPES,
            hypothesis_template="This text demonstrates {}."
        )
        return result["labels"][0]
    except Exception:
        return "Traditional environmental observations"

def detect_exceptions(paragraph: str) -> str:
    """
    Rule-based extinction/endangerment detection.
    Copies verbatim sentence from source — no generation.
    """
    sentences = [s.text.strip() for s in nlp(paragraph).sents]

    for sentence in sentences:
        sl = sentence.lower()
        if sentence.lower().startswith("before the"):
            continue

        if re.search(r'\b(table|figure|source:|chapter)\b', sentence.lower()):
            continue
        for signal in EXTINCTION_SIGNALS:
            if signal in sl and len(sentence.split()) > 8:
                return sentence  # Return verbatim from source

    return "not_applicable"

def generate_confidence_note(paragraph: str, confidence_level: str) -> str:
    """
    Ask Mistral to write confidence_note using ONLY words from paragraph.
    Hallucination verifier checks output against source.
    """
    prompt = f"""You are writing a confidence note for a research entry.
Confidence level: {confidence_level}
Write ONE sentence explaining why this confidence level is appropriate.
Use ONLY information from this text. Do not add any external knowledge.
Text: {paragraph[:400]}
Confidence note:"""

    payload = {
        "model": MISTRAL_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 80}
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        note = r.json().get("response", "").strip()
        note = note.split("\n")[0].strip()

        # Hallucination verifier — check word overlap with source
        note_words = set(w.lower() for w in note.split() if len(w) > 4)
        para_words = set(w.lower() for w in paragraph.split() if len(w) > 4)
        overlap = len(note_words & para_words) / max(len(note_words), 1)

        if overlap < 0.3:
            # Hallucination detected — fall back to rule-based
            return f"Confidence assigned as {confidence_level} based on field observation documented in source."

        return note

    except Exception:
        return f"Confidence assigned as {confidence_level} based on field observation documented in source."

def assess_confidence(paragraph: str) -> str:
    """Rule-based confidence assessment. No generation."""
    pl = paragraph.lower()

    # High: field survey + quantified data
    if ("field survey" in pl or "field observation" in pl) and \
       any(c in pl for c in ["%", "respondent", "km", "hectare"]):
        return "High"

    # Medium: field survey cited only
    if "field survey" in pl or "field interview" in pl or \
       "field observation" in pl:
        return "Medium"

    # Medium: elder recall or community claim
    if any(s in pl for s in ["claimed", "recall", "remember",
                               "elderly", "elder", "according to"]):
        return "Medium"

    if any(s in pl for s in ["household interview", "semi-structured",
                             "respondents", "informants", "participants",
                             "data were collected", "interviews conducted"]):
        return "Medium"
    # Low: no direct evidence
    return "Low"

def extract_keywords(paragraph: str, location: str = "") -> list[str]:
    """Extract keywords using NER and pattern matching. No generation."""
    keywords = set()
    doc = nlp(paragraph)

    # Named entities
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT", "GPE", "LOC", "NORP"]:
            word = ent.text.strip()
            if len(word) > 3 and word.lower() not in BANNED_KEYWORDS:
                keywords.add(word)

    # A.chik terms (Mi. misi, junga, thura etc)
    achik = re.findall(r'\b[A-Z][a-z]*\.[a-z]+\b', paragraph)
    keywords.update(achik)

    # Bengali months
    months = ["Kartik", "Chaitra", "Falgun", "Baishakh", "Ashar",
              "Shraban", "Bhadra", "Ashwin", "Agrahayan", "Poush",
              "Magh", "Phalgun"]
    for m in months:
        if m in paragraph:
            keywords.add(m)

    # Remove banned
    location_words = set(location.lower().split())
    keywords = {k for k in keywords
                if k.lower() not in BANNED_KEYWORDS
                and k.lower() not in location_words
                and k.lower() not in {"repository", "institutional", "university ins"}}

    keywords = {
        k for k in keywords
        if '\n' not in k
           and len(k.split()) <= 3
           and not re.search(r'\b(table|figure|chapter|respondent|percentage)\b', k.lower())
           and not re.search(r'\d', k)
    }
    return list(keywords)[:6]

def extract_entry(paragraph: str, source_citation: str,
                  page: int, location: str) -> dict:
    """Build complete entry using hybrid approach."""

    # Semantic facts — verbatim, zero hallucination
    semantic_facts = extract_best_sentences(paragraph, n=3)
    if not semantic_facts:
        return None

    # Category and knowledge type — classification, no generation
    category = classify_category(paragraph)
    knowledge_type = classify_knowledge_type(paragraph)

    # Exceptions — rule-based verbatim copy
    exceptions = detect_exceptions(paragraph)

    # Confidence — rule-based
    confidence_level = assess_confidence(paragraph)

    # Confidence note — Mistral constrained + hallucination check
    confidence_note = generate_confidence_note(paragraph, confidence_level)

    # Keywords — NER + regex
    keywords = extract_keywords(paragraph, location)

    return {
        "id": "PENDING",
        "raw_text": paragraph,
        "semantic_facts": semantic_facts,
        "location": location,
        "knowledge_type": knowledge_type,
        "category": category,
        "exceptions": exceptions,
        "confidence_level": confidence_level,
        "confidence_note": confidence_note,
        "source": {"citation": source_citation, "page": str(page)},
        "keywords": keywords
    }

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

    methodology_fact_signals = [
        "data were collected",
        "study was conducted",
        "semi structured questionnaire",
        "sampling intensity",
        "purpose of this study",
        "respondents were free"
    ]

    non_content_signals = [
        "regular article",
        "journal of forest science",
        "department of",
        "corresponding author",
        "tel:",
        "e-mail:",
        "received:",
        "revised:",
        "accepted:",
        "abstract",
        "keywords"
    ]

    raw_l = raw.lower()
    raw_start = raw_l[:500]

    if any(s in raw_start for s in [
        "regular article",
        "abstract",
        "keywords",
        "corresponding author",
        "received:",
        "revised:",
        "accepted:"
    ]):
        issues.append("FAIL 17: front matter/header/abstract paragraph, not extractable knowledge")

    if any(s in raw.lower() for s in methodology_fact_signals):
        issues.append("FAIL 16: methodology/background paragraph, not extractable knowledge")

    if not raw or len(raw) < 50:
        issues.append("FAIL 1: raw_text too short")

    if not isinstance(facts, list) or len(facts) == 0:
        issues.append("FAIL 2: semantic_facts empty")
    else:
        bad_fact_count = sum(1 for f in facts if is_bad_fact(f))

        if bad_fact_count > 0:
            issues.append(f"FAIL 14: {bad_fact_count} OCR-damaged semantic fact(s)")

        if len(facts) < 2:
            issues.append("FAIL 15: fewer than 2 usable semantic facts")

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

def is_table_chunk(text: str) -> bool:
    tl = text.lower()

    if "table" in tl[:50]:
        return True

    lines = text.split("\n")
    numeric_lines = sum(1 for l in lines if re.search(r'\d+', l))

    if numeric_lines / max(len(lines), 1) > 0.4:
        return True

    if len(re.findall(r'\b[A-Z]{1,3}\b', text)) > 10:
        return True

    return False

def extract_entries(paragraphs: list[dict], source_citation: str,
                    location: str) -> list[dict]:
    print(f"\nStep 3: Extracting {len(paragraphs)} paragraphs...")
    entries = []
    skipped = 0

    for i, para in enumerate(paragraphs, 1):
        text = para["text"]
        page = para["page"]
        if is_table_chunk(text):
            print("    → SKIP (table)")
            skipped += 1
            continue
        print(f"  [{i}/{len(paragraphs)}] p{page}: {text[:50]}...")

        entry = extract_entry(text, source_citation, page, location)

        if entry is None:
            print(f"    → SKIP")
            skipped += 1
            continue

        print(f"    → {entry['category']} | {entry['confidence_level']}")
        entries.append(entry)

    print(f"\n  Extracted: {len(entries)} | Skipped: {skipped}")
    return entries

def run_pipeline(pdf_path, output_path, source_citation, location,
                 existing_dataset=None, start_page=None, end_page=None):

    print("=" * 60)
    print("MANDI HYBRID EXTRACTION PIPELINE")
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

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Hybrid Extraction Pipeline")
    p.add_argument("--pdf", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--source-citation", default="Unknown source.")
    p.add_argument("--location", default="Modhupur, Tangail, Bangladesh")
    p.add_argument("--existing-dataset", default=None)
    p.add_argument("--start-page", type=int, default=None)
    p.add_argument("--end-page", type=int, default=None)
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