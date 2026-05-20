import pymupdf4llm
import spacy
import json
import re
import os
import argparse
from pathlib import Path

# Load spaCy
nlp = spacy.load("en_core_web_sm")

# ── PAPERS TO EXTRACT ─────────────────────────────────────────────────────────

PAPERS = [
    {
        "pdf": "9.-Traditional-farming-system-of-Garo-tribe-in-Netrokona-district-of-Bangladesh.pdf",
        "output": "netrokona_extracted.json",
        "citation": "Uddin MS, Ahmed R, Khan MFK, Khan MASA, Rahman MS (2017). Traditional farming system of Garo tribe in Netrokona district of Bangladesh. Journal of Agroforestry and Environment, Vol 1, Issue 1",
        "location": "Durgapur, Netrokona, Bangladesh"
    },
    {
        "pdf": "A_case_study_on_the_Garo.pdf",
        "output": "sal_forest_extracted.json",
        "citation": "Muhammed N, Chakma S, Masum MFH, Hossain MM, Oesten G (2011). A case study on the Garo ethnic people of the Sal forests in Bangladesh. International Journal of Social Forestry, 4(2), 197-211",
        "location": "Madhupur, Tangail, Bangladesh"
    },
]

DEFAULT_CITATION = "Benchmark input dataset. Citation not supplied."
DEFAULT_LOCATION = "Not specified"

# ── SECTION SKIP LIST (References and Methodology only) ──────────────────────

SKIP_SECTIONS = [
    "references",
    "methodology",
    "methods",
    "bibliography",
    "literature cited",
    "survey tools",
    "material and methods",
    "introduction",
    "abstract",
    "background",
    "literature review",
    "review of literature"
]

# ── STAGE 1: KEYWORD FILTER ───────────────────────────────────────────────────

REJECT_SIGNALS = [
    "et al.", "doi:", "http://", "https://", "issn ",
    "references", "bibliography", "works cited",
    "acknowledgement", "acknowledgment", "the authors would like",
    "questionnaire", "vol.", " pp.", "university press",
    "dhaka:", "limited, dhaka", "cited in",
    "daily star", "published on", "st. paul", "eburon press",
    "uitgeverij", "oxford university", "cambridge university",
    "corresponding author", "received:", "accepted:",
    # Intro/definition signals
    "we define indigenous", "we define knowledge",
    "history and origin", "origin of the garo",
    "resemble physically", "offered by ethnologists",
    "theories offered by", "major theories",
    # Reference entry signals
    "tribal culture of bangladesh",
    "applied ethnobotany",
    "in r.l. banik", "in saha, c.",
    "st. paul's church",
]

INCLUDE_KEYWORDS = [
    # Community
    "garo", "mandi", "tribe", "indigenous", "community", "traditional",
    # Environment & climate
    "rain", "rainfall", "flood", "drought", "season", "monsoon",
    "soil", "water", "temperature", "climate", "weather", "forest",
    "tree", "river", "storm", "wind", "erosion", "land", "ecosystem",
    # Farming & food
    "crop", "harvest", "cultivat", "farm", "paddy", "rice", "plant",
    "yield", "seed", "fish", "pond", "livestock", "fuelwood", "timber",
    "winter", "summer", "rainy", "dry", "humid", "fungus", "insect",
    "pest", "nursery", "floodwater", "hedge", "tilla", "jhum",
    "food", "medicine", "festival", "ritual", "practice", "knowledge",
    "livelihood", "homestead", "agroforestry", "deforest", "migration",
    # Species
    "sal", "bamboo", "jackfruit", "taro", "ginger", "turmeric",
    "banana", "cassava", "aman", "boro", "aus", "pineapple", "neem",
    "maize", "mustard", "groundnut", "supari"
]

# ── STAGE 1b: QUALITY CHECK LISTS ────────────────────────────────────────────

METHODOLOGY_SIGNALS = [
    "this study", "the present study", "the current study",
    "this research", "this paper", "the research",
    "were randomly selected", "were purposively selected",
    "were selected as", "sample size", "data were collected",
    "data was collected", "questionnaire was", "interviews were conducted",
    "study was conducted", "it is recommended", "it is suggested",
    "further research", "future research", "statistically significant",
    "p-value", "regression", "null hypothesis", "standard deviation",
    "figure shows", "table shows", "as shown in figure",
    "refer to table", "swot analysis",
    "were interviewed", "were conducted", "were collected",
    "sampling intensity", "semi-structured questionnaire"
]

DEMOGRAPHIC_SIGNALS = [
    "literacy rate", "education rate", "% were male", "% were female",
    "% of the total", "primary level", "secondary level",
    "per capita", "household income", "monthly expenditure",
    "population density", "census", "sex ratio"
]

CONCLUSION_SIGNALS = [
    "in conclusion", "to conclude", "in summary",
    "the study concludes", "it can be concluded",
    "government should", "ngo should", "policy makers",
    "it is necessary to", "there is a need to",
    "should be provided", "should be introduced",
    "should be encouraged",
    "it is concluded that", "the study recommends"
]

SOCIAL_SIGNALS = [
    "ethnic identity", "clan name", "sub-clan", "matrilineal",
    "matrilocal", "exogamous", "endogamous", "marriage practice",
    "mother lineage", "property inherited", "inheritance pattern",
    "converted to christian", "converted to islam",
    "traditional dress", "traditional attire", "wear a turban",
    "wear bangles", "wear ornament",
    "land rights", "human rights", "political support",
    "eco-park", "protest against", "youths were killed",
    "social forestry failed", "corruption in", "illegal settlement",
    "marginalized ethnic", "land tenure",
    "socio-economic status", "literacy rate", "per capita",
    "journal of", "international journal", "number 2, december",
    "benefit sharing", "sale proceeds", "apex body",
    "history and origin", "origin of the garo",
    "resemble physically", "ethnologists and archeologists",
    "major theories", "offered by ethnologists",
    "sangma, marak and momin", "divided into three chatchi",
    "sub-clan", "seriously injured", "were injured",
    "national level", "international bodies",
    "forest department halted"
]

COMMUNITY_SUBJECTS = [
    "garo", "mandi", "they ", "their ", "the community",
    "the tribe", "farmers", "households", "indigenous people",
    "the garos", "local people", "indigenous communities",
    "tribal", "community members", "villagers"
]

ACTION_VERBS = [
    "plant", "grow", "harvest", "collect", "cultivat", "use ",
    "apply", "store", "manage", "practice", "follow", "prepare",
    "build", "make ", "keep ", "protect", "reduce", "prevent",
    "orient", "select", "broadcast", "sow ", "weed", "plough",
    "transplant", "irrigat", "fertili", "depend on", "observe",
    "mix ", "dry ", "process", "preserve", "extract", "rely on",
    "fish", "hunt", "gather", "cook", "eat", "celebrate"
]

NATURE_DOMAINS = [
    "crop", "rice", "paddy", "maize", "vegetable", "fruit",
    "seed", "seedling", "nursery", "harvest", "cultivat", "tillage",
    "plough", "fertiliz", "manure", "weed", "pest", "insect",
    "irrigat", "flood", "monsoon", "season", "winter", "summer",
    "rainy", "dry season", "forest", "tree", "soil", "water",
    "land", "river", "storm", "wind", "temperature", "humidity",
    "erosion", "fuelwood", "timber", "bamboo", "livestock",
    "cattle", "fish", "pond", "homestead", "agroforestry", "jhum",
    "food", "medicine", "medicinal", "tilla", "haor", "boro",
    "aman", "aus", "woodlot", "dao", "sal", "neem", "jackfruit",
    "taro", "ginger", "turmeric", "banana", "pineapple"
]

FIRST_PERSON_SIGNALS = [
    "i also ", "i took ", "my interviews", "my study",
    "my research", "my fieldwork", "i consider",
    "i found ", "i observed ", "in my study"
]

# ── CATEGORY MAP ─────────────────────────────────────────────────────────────

CATEGORY_MAP = {
    "flood": "Flood Response",
    "floodwater": "Flood Response",
    "drought": "Drought Response",
    "irrigation": "Drought Response",
    "rain": "Rain Prediction",
    "rainfall": "Rain Prediction",
    "season": "Seasonal Observation",
    "storm": "Seasonal Observation",
    "wind": "Seasonal Observation",
    "temperature": "Seasonal Observation",
    "humidity": "Seasonal Observation",
    "climate": "Seasonal Observation",
    "weather": "Seasonal Observation",
    "festival": "Seasonal Observation",
    "winter": "Seasonal Observation",
    "monsoon": "Seasonal Observation",
    "soil": "Soil Assessment",
    "fertiliz": "Soil Assessment",
    "crop": "Crop Timing",
    "harvest": "Crop Timing",
    "seedling": "Crop Timing",
    "nursery": "Crop Timing",
    "seed": "Crop Timing",
    "sow": "Crop Timing",
    "plant": "Plant Use",
    "timber": "Plant Use",
    "forest": "Plant Use",
    "sal": "Plant Use",
    "bamboo": "Plant Use",
    "neem": "Plant Use",
    "medicine": "Plant Use",
    "medicinal": "Plant Use",
    "fuelwood": "Plant Use",
    "tree": "Plant Use",
    "farming": "Farming Adaptation",
    "cultivat": "Farming Adaptation",
    "jhum": "Farming Adaptation",
    "agroforestry": "Farming Adaptation",
    "homestead": "Farming Adaptation",
    "weed": "Farming Adaptation",
    "mulch": "Farming Adaptation",
    "fodder": "Farming Adaptation",
    "manure": "Farming Adaptation",
    "ash": "Farming Adaptation",
    "fallow": "Farming Adaptation",
    "livelihood": "Farming Adaptation",
    "subsistence": "Farming Adaptation",
    "occupation": "Farming Adaptation",
    "fish": "Farming Adaptation",
    "hunt": "Farming Adaptation",
    "food": "Farming Adaptation",
    "livestock": "Farming Adaptation",
    "cattle": "Farming Adaptation",
}

KNOWLEDGE_TYPE_MAP = {
    "Flood Response": "Local indicators of climate variability",
    "Drought Response": "Agricultural adaptation strategies",
    "Rain Prediction": "Seasonal forecasting practices",
    "Seasonal Observation": "Traditional environmental observations",
    "Soil Assessment": "Local indicators of climate variability",
    "Crop Timing": "Agricultural adaptation strategies",
    "Plant Use": "Traditional environmental observations",
    "Farming Adaptation": "Agricultural adaptation strategies",
}

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def clean_text(text):
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'- ', '', text)
    text = re.sub(r'\*\*|__|\*|_', '', text)
    text = re.sub(r'#+\s', '', text)
    return text

def is_skip_section(text):
    text_lower = text.lower().strip()
    # Standard section heading match
    if any(text_lower.startswith(s) or text_lower == s for s in SKIP_SECTIONS):
        return True
    return False

def is_reference_entry(text):
    """Detect individual reference/bibliography entries"""
    import re as _re
    text_lower = text.lower()

    # Hard reject if starts with ". Author," pattern (common in reference lists)
    if _re.match(r'^\.\s+[A-Z][a-z]+,', text.strip()):
        return True

    # Hard reject if very short and contains year + publisher
    if len(text.split()) < 30:
        if _re.search(r'(19|20)\d{2}', text):
            if any(s in text_lower for s in [
                "press", "publisher", "journal", "university",
                " pp.", "vol.", "ed.", "eds.", "in r.l.", "in saha",
                "dhaka,", "tangail,", "church,", "magazine"
            ]):
                return True

    # Standard pattern matching
    patterns = [
        r'^[A-Z][a-z]+,\s+[A-Z][\.\s]',
        r'^[A-Z][a-z]+\s+[A-Z][a-z]+,\s+[A-Z]',
        r'(19|20)\d{2}.*(press|publisher|journal|university|pp\.|vol\.|ed\.)',
        r'^\.\s+[A-Z][a-z]+,\s+[A-Z]',
    ]
    matches = sum(1 for p in patterns if _re.search(p, text, _re.IGNORECASE))
    return matches >= 2

def is_title_page(text):
    """Detect paper title pages and headers"""
    text_lower = text.lower().strip()
    title_signals = [
        "a case study on",
        "international journal of",
        "journal of agroforestry",
        "corresponding author",
        "received:",
        "accepted:",
        "email:",
        "doi:",
        "issn",
        "@gmail", "@yahoo", "@hotmail",
        "volume ", "issue ", "pages "
    ]
    return any(s in text_lower for s in title_signals) and len(text.split()) < 80

# ── STAGE 1: KEYWORD FILTER ───────────────────────────────────────────────────

def stage1_keyword_filter(text):
    text_lower = text.lower()
    if any(s in text_lower for s in REJECT_SIGNALS):
        return False
    return any(k in text_lower for k in INCLUDE_KEYWORDS)

# ── STAGE 1b: QUALITY CHECK ───────────────────────────────────────────────────

def stage1b_quality_check(text):
    words = text.split()
    text_lower = text.lower().strip()

    # Too short
    if len(words) < 15:
        return False, "too short"

    # Garbled text
    avg_word_len = sum(len(w) for w in words) / len(words)
    if avg_word_len < 3.5:
        return False, "garbled text"

    # Too many single-char words
    single_char = sum(1 for w in words if len(w) == 1)
    if single_char / len(words) > 0.25:
        return False, "garbled text"

    # Table/numeric data
    num_count = len(re.findall(r'\b[0-9]+\b', text))
    if num_count / len(words) > 0.35:
        return False, "table or numeric data"

    # 3+ inline citations
    inline_citations = re.findall(
        r'[(][A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?[,.]?\s*\d{4}[a-z]?[)]',
        text
    )
    if len(inline_citations) >= 3:
        return False, "reference-heavy paragraph"

    # Starts with citation pattern
    first_60 = text.strip()[:60]
    if re.match(r'^[(][A-Z][a-z]+.*?\d{4}[)]', first_60):
        return False, "starts with citation"

    # Abstract or keywords section
    if any(s in text_lower for s in ["keywords:", "abstract:", "abstract —", "doi:"]):
        return False, "abstract or keywords section"

    # Methodology language
    if any(s in text_lower for s in METHODOLOGY_SIGNALS):
        return False, "methodology language"

    # Demographic data
    if any(s in text_lower for s in DEMOGRAPHIC_SIGNALS):
        return False, "demographic data"

    # Conclusion/recommendation
    if any(s in text_lower for s in CONCLUSION_SIGNALS):
        return False, "conclusion or recommendation"

    # First person researcher language
    if any(s in text_lower for s in FIRST_PERSON_SIGNALS):
        return False, "first person researcher language"

    # Social/identity/political content
    if any(s in text_lower for s in SOCIAL_SIGNALS):
        return False, "social or political content"

    # Community subject check loosened - passive voice entries still valid
    # Only reject if no community mention AND no practice indicator at all
    has_community = any(s in text_lower for s in COMMUNITY_SUBJECTS)
    has_practice = any(k in text_lower for k in [
        "traditional", "indigenous", "tribal", "local", "achik",
        "their land", "their forest", "their farm", "their crop",
        "garo land", "mandi land", "community land"
    ])
    if not has_community and not has_practice:
        return False, "no community subject or practice indicator"

    # Must relate to nature/farming domain
    if not any(d in text_lower for d in NATURE_DOMAINS):
        return False, "no farming or nature domain"

    return True, "ok"

# ── STAGE 2: CHECKLIST SCORING ────────────────────────────────────────────────

def checklist_score(text):
    """
    5-point checklist per filtering guideline:
    1. Mentions Garo/Mandi community
    2. Relates to nature, land, forest, livelihood or environment
    3. Describes something the community does, did or knows (incl. historical)
    4. Specific enough — has quantities, named species or place names
    5. Gives picture of traditional life before/after environmental disruption
    """
    score = 0
    text_lower = text.lower()

    # 1. Community mention
    if any(w in text_lower for w in ["garo", "mandi", "tribe", "indigenous",
                                      "community", "traditional", "tribal"]):
        score += 1

    # 2. Nature/livelihood domain
    if any(k in text_lower for k in INCLUDE_KEYWORDS):
        score += 1

    # 3. Action verb or historical practice
    historical = ["used to", "traditionally", "historically", "once practiced",
                  "had been", "were known", "relied on", "depended on",
                  "practiced", "followed", "observed", "cultivated"]
    if any(v in text_lower for v in ACTION_VERBS) or any(h in text_lower for h in historical):
        score += 1

    # 4. Specific enough
    if re.search(r'\d+', text):
        score += 1
    elif any(w in text_lower for w in [
        "sal", "bamboo", "jackfruit", "taro", "ginger", "turmeric",
        "banana", "cassava", "aman", "boro", "aus", "pineapple", "neem",
        "rice", "maize", "mustard", "groundnut", "dao", "jhum", "haor",
        "netrokona", "madhupur", "mymensingh", "tangail", "durgapur"
    ]):
        score += 1

    # 5. Traditional baseline or environmental disruption indicator
    baseline = [
        "traditional", "ancestral", "age-old", "generations", "time immemorial",
        "historically", "passed down", "used to", "once", "formerly", "in the past",
        "before", "originally", "now", "today", "currently", "changed", "lost",
        "threatened", "no longer", "decline", "depend on forest", "depend on land",
        "livelihood", "subsistence", "forest dependent", "natural resource",
        "land", "soil", "water", "seed", "tree", "crop", "field", "house",
        "forest", "garden", "nursery", "straw", "tool", "dao", "plough",
        "cattle", "livestock"
    ]
    if any(b in text_lower for b in baseline):
        score += 1

    return score

# ── STAGE 3: SEMANTIC FACTS EXTRACTION ───────────────────────────────────────

def extract_semantic_facts(text):
    """
    Extract array of atomic statements from paragraph.
    Each fact is one clear standalone claim directly from the text.
    """
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents]
    text_lower = text.lower()

    facts = []
    for sent in sentences:
        sent_lower = sent.lower()
        # Keep sentences that have community subject + action verb + domain
        has_community = any(s in sent_lower for s in COMMUNITY_SUBJECTS)
        has_action = any(v in sent_lower for v in ACTION_VERBS)
        has_domain = any(d in sent_lower for d in NATURE_DOMAINS)
        if has_community and (has_action or has_domain) and len(sent.split()) > 6:
            facts.append(sent)

    # If no facts found via filter, take first 2 meaningful sentences
    if not facts:
        for sent in sentences:
            if len(sent.split()) > 8:
                facts.append(sent)
            if len(facts) >= 2:
                break

    return facts[:4]  # Max 4 atomic facts per entry

# ── STAGE 4: CATEGORY AND CONFIDENCE ─────────────────────────────────────────

def get_category(text):
    text_lower = text.lower()
    for kw, cat in CATEGORY_MAP.items():
        if kw in text_lower:
            return cat
    return "Farming Adaptation"

def get_confidence(text):
    text_lower = text.lower()
    high_signals = ["always", "traditionally", "since time immemorial",
                    "every ", "regularly", "consistently", "all garo",
                    "all the garo", "never use chemical"]
    low_signals = ["sometimes", "occasionally", "may ", "might ",
                   "possibly", "perhaps", "inferred", "seems"]
    if any(s in text_lower for s in high_signals):
        return "High", "Described as a consistent and well-established community practice"
    if re.search(r'\b\d+\s*(kg|cm|ha|hectare|ton|year|day|month|%|km)\b', text_lower):
        return "High", "Contains specific measurable quantities confirming established practice"
    if any(s in text_lower for s in low_signals):
        return "Low", "Stated tentatively in source with uncertain frequency or scope"
    return "Medium", "Stated once in source with no corroborating confirmation documented"

def get_keywords(text):
    """Extract 4-6 specific discriminative keywords — exclude mandi/garo (too generic)"""
    text_lower = text.lower()
    specific_terms = [
        # Species names
        "sal", "shorea robusta", "bamboo", "jackfruit", "artocarpus", "taro",
        "colocasia", "ginger", "zingiber", "turmeric", "curcuma", "banana",
        "cassava", "manihot", "aman", "boro", "aus", "pineapple", "ananas",
        "neem", "maize", "mustard", "groundnut", "supari", "albizia", "chechhra",
        # Practice names
        "jhum", "shifting cultivation", "jum", "wangala", "agroforestry",
        "agrosilvipastoral", "agrisilvicultural", "woodlot", "participatory forestry",
        # Tools & techniques
        "dao", "plough", "rotary weeder", "laddering",
        # Seasonal terms
        "kal baishaki", "monsoon", "boro season", "aman season",
        "pre-monsoon", "winter harvest",
        # Land types
        "tilla", "baid", "chala", "haor", "plain land", "homestead",
        # Agricultural practices
        "nursery bed", "seedling transplant", "pre-germination",
        "weed mulch", "cow dung manure", "ash pesticide",
        "flood-free land", "south-facing", "northwest windbreak",
        # Forest products
        "fuelwood collection", "medicinal plants", "timber harvest",
        "forest fodder", "forest implements",
    ]
    found = [term for term in specific_terms if term in text_lower]

    # Also extract numbers with units as keywords
    measurements = re.findall(r'\d+[\-\d]*\s*(?:cm|kg|ha|hectare|day|days|year|years|%|hour|hours)', text_lower)
    found.extend(measurements[:2])

    # Deduplicate and limit
    seen = set()
    unique = []
    for k in found:
        if k not in seen:
            seen.add(k)
            unique.append(k)

    # Fallback if not enough specific terms
    if len(unique) < 4:
        fallback = [kw for kw in INCLUDE_KEYWORDS
                    if kw in text_lower
                    and kw not in ["garo", "mandi", "tribe", "indigenous",
                                   "community", "traditional", "land", "water",
                                   "tree", "plant", "food", "fish"]]
        for fb in fallback:
            if fb not in seen:
                seen.add(fb)
                unique.append(fb)
            if len(unique) >= 6:
                break

    return unique[:6]

def generate_id(index, category, paper_code):
    cat_codes = {
        "Flood Response": "FR",
        "Drought Response": "DR",
        "Rain Prediction": "RP",
        "Seasonal Observation": "SO",
        "Soil Assessment": "SA",
        "Crop Timing": "CT",
        "Plant Use": "PU",
        "Farming Adaptation": "FA",
    }
    code = cat_codes.get(category, "FA")
    return f"MK-AUTO-{paper_code}-{code}-{str(index).zfill(3)}"

def safe_paper_code(pdf_path, index):
    stem = Path(pdf_path).stem
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-").upper()
    parts = [part for part in cleaned.split("-") if part]
    if not parts:
        return f"P{index}"
    if parts[0].isdigit() and len(parts) > 1:
        return f"{parts[0]}-{parts[1][:10]}"
    return "-".join(parts[:2])[:16].strip("-") or f"P{index}"

def safe_output_name(pdf_path):
    stem = Path(pdf_path).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "document"

def discover_input_papers(input_dir):
    pdf_paths = sorted(Path(input_dir).glob("*.pdf"))
    papers = []
    for index, pdf_path in enumerate(pdf_paths, start=1):
        papers.append({
            "pdf": str(pdf_path),
            "output": f"{safe_output_name(pdf_path)}_extracted.json",
            "citation": DEFAULT_CITATION,
            "location": DEFAULT_LOCATION,
            "paper_code": safe_paper_code(pdf_path, index)
        })
    return papers

# ── MAIN EXTRACTION ───────────────────────────────────────────────────────────

def extract_from_pdf(pdf_path, citation, location, paper_code):
    print(f"\n{'='*60}")
    print(f"PROCESSING: {pdf_path}")
    print(f"{'='*60}")

    pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
    print(f"Pages found: {len(pages)}\n")

    entries = []
    entry_counter = 1
    current_section = ""

    # Counters
    total = 0
    s1_pass = 0
    s1b_pass = 0
    s2_pass = 0

    for page_data in pages:
        metadata = page_data.get("metadata", {})
        page_num = metadata.get("page", None)
        if page_num is None:
            page_num = page_data.get("page", None)
        if page_num is None:
            page_num = metadata.get("page_number", None)
        if isinstance(page_num, int):
            page_num = page_num + 1
        if page_num is None:
            page_num = "unknown"

        text = page_data.get("text", "")
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]

        for para in paragraphs:
            clean = clean_text(para)
            if len(clean) < 60:
                continue
            total += 1

            # Detect and skip title pages
            if is_title_page(clean):
                continue

            # Detect and skip individual reference entries
            if is_reference_entry(clean):
                continue

            # Section tracking - skip intro, abstract, references, methodology
            first_words = clean[:60].lower().strip()
            if is_skip_section(first_words):
                current_section = "skip"
            elif any(k in first_words for k in [
                "results", "discussion", "finding", "traditional",
                "plain land", "homestead", "conclusion",
                "cultural", "socio", "garo", "the garo",
                "kinship", "religion", "agriculture",
                "sal forest", "demography", "population",
                "study area"
            ]):
                current_section = "keep"

            if current_section == "skip":
                continue

            # Stage 1 — keyword filter
            if not stage1_keyword_filter(clean):
                continue
            s1_pass += 1

            # Stage 1b — quality check
            ok, reason = stage1b_quality_check(clean)
            if not ok:
                continue
            s1b_pass += 1

            # Stage 2 — checklist scoring (threshold 4/5)
            score = checklist_score(clean)
            if score < 4:
                continue
            s2_pass += 1

            # Stage 3 — extract structured data
            category = get_category(clean)
            knowledge_type = KNOWLEDGE_TYPE_MAP.get(category, "Agricultural adaptation strategies")
            confidence_level, confidence_note = get_confidence(clean)
            semantic_facts = extract_semantic_facts(clean)
            keywords = get_keywords(clean)

            entry = {
                "id": generate_id(entry_counter, category, paper_code),
                "raw_text": clean,
                "semantic_facts": semantic_facts,
                "location": location,
                "knowledge_type": knowledge_type,
                "category": category,
                "exceptions": "No exceptions documented in source",
                "confidence_level": confidence_level,
                "confidence_note": confidence_note,
                "source": {
                    "citation": citation,
                    "page": str(page_num)
                },
                "keywords": keywords
            }

            entries.append(entry)
            print(f"  Entry {entry_counter:02d} | Page {page_num} | {category} | Score {score}/5 | Conf: {confidence_level}")
            entry_counter += 1

    print(f"\n--- SUMMARY for {pdf_path} ---")
    print(f"  Total paragraphs:          {total}")
    print(f"  Passed Stage 1 (keywords): {s1_pass}")
    print(f"  Passed Stage 1b (quality): {s1b_pass}")
    print(f"  Passed Stage 2 (checklist):{s2_pass}")
    print(f"  Final entries extracted:   {len(entries)}")

    return entries

# ── RUN ALL PAPERS ────────────────────────────────────────────────────────────

if __name__ == "__main__" and False:
    print("\n" + "="*60)
    print("  CLIMATE KNOWLEDGE EXTRACTION PIPELINE")
    print("  spaCy Rule-Based Extraction Pipeline")
    print("  Filtering: groupmate-aligned quality checks")
    print("  semantic_facts: array of atomic statements")
    print("="*60)

    all_results = []
    paper_codes = ["NF", "SF"]

    for i, paper in enumerate(PAPERS):
        pdf_path = paper["pdf"]
        paper_code = paper_codes[i] if i < len(paper_codes) else f"P{i+1}"

        if not os.path.exists(pdf_path):
            print(f"\nWARNING: Could not find '{pdf_path}' — skipping.")
            continue

        entries = extract_from_pdf(
            pdf_path,
            paper["citation"],
            paper["location"],
            paper_code
        )

        with open(paper["output"], "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        print(f"  Saved to: {paper['output']}")

        all_results.extend(entries)

    with open("all_extracted.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"ALL DONE")
    print(f"{'='*60}")
    print(f"Total entries across all papers: {len(all_results)}")
    print(f"Individual files:")
    print(f"  netrokona_extracted.json")
    print(f"  sal_forest_extracted.json")
    print(f"Combined file:")
    print(f"  all_extracted.json")
    print(f"{'='*60}\n")


def run_papers(papers, output_dir="."):
    print("\n" + "="*60)
    print("  CLIMATE KNOWLEDGE EXTRACTION PIPELINE")
    print("  spaCy Rule-Based Extraction Pipeline")
    print("  Filtering: groupmate-aligned quality checks")
    print("  semantic_facts: array of atomic statements")
    print("="*60)

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    all_results = []
    paper_codes = ["NF", "SF"]

    for i, paper in enumerate(papers):
        pdf_path = paper["pdf"]
        paper_code = paper.get("paper_code") or (paper_codes[i] if i < len(paper_codes) else f"P{i+1}")

        if not os.path.exists(pdf_path):
            print(f"\nWARNING: Could not find '{pdf_path}' - skipping.")
            continue

        entries = extract_from_pdf(
            pdf_path,
            paper["citation"],
            paper["location"],
            paper_code
        )

        output_path = output_root / paper["output"]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        print(f"  Saved to: {output_path}")

        all_results.extend(entries)

    combined_path = output_root / "all_extracted.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("ALL DONE")
    print(f"{'='*60}")
    print(f"Total entries across all papers: {len(all_results)}")
    print("Combined file:")
    print(f"  {combined_path}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Run Ratul's extraction pipeline.")
    parser.add_argument("--input-dir", default=None, help="Directory containing benchmark PDFs.")
    parser.add_argument("--output-dir", default=".", help="Directory for JSON outputs.")
    args = parser.parse_args()

    papers = discover_input_papers(args.input_dir) if args.input_dir else PAPERS
    if not papers:
        print(f"No PDF files found in input directory: {args.input_dir}")
        return
    run_papers(papers, args.output_dir)


if __name__ == "__main__":
    main()
