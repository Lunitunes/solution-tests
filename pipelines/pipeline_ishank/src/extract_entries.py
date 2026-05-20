import json
import re
import requests
import os


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2"


# ── LLM call ───────────────────────────────────────────────────────────────
def call_llm(prompt, timeout=90):
    try:
        res = requests.post(
            OLLAMA_URL,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=timeout
        )
        res.raise_for_status()
        return res.json()["response"].strip()
    except:
        return None


# ── Load examples ──────────────────────────────────────────────────────────
def load_examples(dataset_path="dataset/knowledge.json"):
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            entries = json.loads(f.read().strip() or "[]")
    except:
        return []
    preferred = ["GK-FL-001", "GK-ST-001", "GK-CT-001"]
    examples = [e for e in entries if e.get("id") in preferred]
    return examples if examples else entries[:3]


# ── Duplicate detection ────────────────────────────────────────────────────
def is_duplicate(new_entry, existing_entries):
    new_facts = new_entry.get("semantic_facts", [])
    new_raw = new_entry.get("raw_text", "").lower().strip()
    new_fact = new_facts[0].lower().strip() if new_facts else ""

    for existing in existing_entries:
        ex_facts = existing.get("semantic_facts", [])
        ex_raw = existing.get("raw_text", "").lower().strip()
        ex_fact = ex_facts[0].lower().strip() if ex_facts else existing.get("semantic_fact", "").lower().strip()

        nw = set(new_raw.split())
        ew = set(ex_raw.split())
        if nw and len(nw & ew) / len(nw) > 0.55:
            return True, existing.get("id", "unknown")

        nf = set(new_fact.split())
        ef = set(ex_fact.split())
        if nf and len(nf & ef) / len(nf) > 0.60:
            return True, existing.get("id", "unknown")

    return False, None


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1 — Python keyword filter
# Fast rejection of obvious non-relevant paragraphs using structural signals.
# No LLM. Works for any academic PDF.
# ══════════════════════════════════════════════════════════════════════════
def stage1_keyword_filter(text):
    text_lower = text.lower()

    # Structural reject signals — present in any academic paper
    reject = [
        # Citations and references
        "et al.", "doi:", "http://", "https://", "issn ",
        # Bibliography markers
        "references", "bibliography", "works cited",
        # Acknowledgements
        "acknowledgement", "acknowledgment", "the authors would like",
        # Obvious methodology
        "questionnaire", "vol.", " pp.", "university press",
        "dhaka:", "limited, dhaka", "cited in"
    ]
    if any(s in text_lower for s in reject):
        return False

    # Must contain at least one domain keyword to be worth processing
    keywords = [
        # Community identifiers
        "garo", "mandi", "tribe", "indigenous", "community", "traditional",
        # Nature and environment
        "rain", "rainfall", "flood", "drought", "season", "monsoon",
        "soil", "water", "temperature", "climate", "weather", "forest",
        "tree", "river", "storm", "wind", "erosion", "land", "ecosystem",
        # Farming and food
        "crop", "harvest", "cultivat", "farm", "paddy", "rice", "plant",
        "yield", "seed", "fish", "pond", "livestock", "fuelwood", "timber",
        "winter", "summer", "rainy", "dry", "humid", "fungus", "insect",
        "pest", "nursery", "floodwater", "hedge", "tilla", "jhum",
        "food", "medicine", "festival", "ritual", "practice", "knowledge",
        "livelihood", "homestead", "agroforestry", "deforest", "migration"
    ]
    return any(k in text_lower for k in keywords)


# ══════════════════════════════════════════════════════════════════════════
# STAGE 1b — Python quality check
# Rejects garbled, incomplete, or non-community paragraphs.
# Uses structural patterns only — no paper-specific strings.
# Works for any academic PDF in any language domain.
# ══════════════════════════════════════════════════════════════════════════
def stage1b_quality_check(text):
    words = text.split()
    text_lower = text.lower().strip()

    # Too short
    if len(words) < 15:
        return False, "too short"

    # Garbled PDF extraction — broken two-column text
    avg_word_len = sum(len(w) for w in words) / len(words)
    if avg_word_len < 3.5:
        return False, "garbled text"

    # More than 25% single-character words = badly extracted
    single_char = sum(1 for w in words if len(w) == 1)
    if single_char / len(words) > 0.25:
        return False, "garbled text"

    # Table or numeric data
    num_count = len(re.findall(r'\b[0-9]+\b', text))
    if num_count / len(words) > 0.35:
        return False, "table/numeric data"

    # 3+ inline citations = reference-heavy methodology paragraph
    inline_citations = re.findall(
        r'[(][A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?[,.]?\s*\d{4}[a-z]?[)]',
        text
    )
    if len(inline_citations) >= 3:
        return False, "reference-heavy paragraph"

    # Starts with a citation pattern = reference entry
    first_60 = text.strip()[:60]
    if re.match(r'^[(][A-Z][a-z]+.*?\d{4}[)]', first_60):
        return False, "starts with citation"

    # Abstract or keywords section
    if any(s in text_lower for s in ["keywords:", "abstract:", "abstract —", "doi:"]):
        return False, "abstract/keywords section"

    # Generic researcher methodology language — appears in any academic paper
    methodology = [
        "this study", "the present study", "the current study",
        "this research", "this paper", "the research",
        "were randomly selected", "were purposively selected",
        "were selected as", "sample size", "data were collected",
        "data was collected", "questionnaire was", "interviews were conducted",
        "study was conducted", "it is recommended", "it is suggested",
        "further research", "future research", "statistically significant",
        "p-value", "regression", "null hypothesis", "standard deviation",
        "figure shows", "table shows", "as shown in figure",
        "refer to table", "swot analysis"
    ]
    if any(s in text_lower for s in methodology):
        return False, "methodology language"

    # Demographic or statistical data
    demographic = [
        "literacy rate", "education rate", "% were male", "% were female",
        "% of the total", "primary level", "secondary level",
        "per capita", "household income", "monthly expenditure",
        "population density", "census", "sex ratio"
    ]
    if any(s in text_lower for s in demographic):
        return False, "demographic data"

    # Conclusion or recommendation
    conclusion = [
        "in conclusion", "to conclude", "in summary",
        "the study concludes", "it can be concluded",
        "based on the findings", "the findings suggest",
        "the results indicate", "the results show",
        "government should", "ngo should", "policy makers",
        "it is necessary to", "there is a need to",
        "should be provided", "should be introduced",
        "should be encouraged"
    ]
    if any(s in text_lower for s in conclusion):
        return False, "conclusion/recommendation"

    # Must have a community subject
    community = [
        "garo", "mandi", "they ", "their ", "the community",
        "the tribe", "farmers", "households", "indigenous people",
        "the garos", "local people", "indigenous communities",
        "tribal", "community members", "villagers"
    ]
    if not any(s in text_lower for s in community):
        return False, "no community subject"

    # Must have at least one action verb — no verb = no practice
    action_verbs = [
        "plant", "grow", "harvest", "collect", "cultivat", "use ",
        "apply", "store", "manage", "practice", "follow", "prepare",
        "build", "make ", "keep ", "protect", "reduce", "prevent",
        "orient", "select", "broadcast", "sow ", "weed", "plough",
        "transplant", "irrigat", "fertili", "depend on", "observe",
        "mix ", "dry ", "process", "preserve", "extract", "rely on"
    ]
    if not any(v in text_lower for v in action_verbs):
        return False, "no action verb — no practice"

    # Must relate to at least one nature/farming domain
    domains = [
        "crop", "rice", "paddy", "maize", "vegetable", "fruit",
        "seed", "seedling", "nursery", "harvest", "cultivat", "tillage",
        "plough", "fertiliz", "manure", "weed", "pest", "insect",
        "irrigat", "flood", "monsoon", "season", "winter", "summer",
        "rainy", "dry season", "forest", "tree", "soil", "water",
        "land", "river", "storm", "wind", "temperature", "humidity",
        "erosion", "fuelwood", "timber", "bamboo", "livestock",
        "cattle", "fish", "pond", "homestead", "agroforestry", "jhum",
        "food", "medicine", "medicinal", "tilla", "haor", "boro",
        "aman", "aus", "woodlot", "agrosilvipasto", "dao", "matta"
    ]
    if not any(d in text_lower for d in domains):
        return False, "no farming/nature domain"

    # First person researcher language — "I conducted", "My interviews"
    first_person = ["i also ", "i took ", "my interviews", "my study",
                    "my research", "my fieldwork", "i consider",
                    "i found ", "i observed ", "in my study"]
    if any(s in text_lower for s in first_person):
        return False, "first person researcher language"

    # Reject social/identity/political content — universal signals
    social_signals = [
        "ethnic identity", "clan name", "sub-clan", "matrilineal",
        "matrilocal", "exogamous", "endogamous", "marriage practice",
        "mother lineage", "property inherited", "inheritance pattern",
        "converted to christian", "converted to islam",
        "traditional dress", "traditional attire", "wear a turban",
        "wear bangles", "wear ornament", "festival is celebrated",
        "cultural festival", "folk culture", "dance to the tune",
        "land rights", "human rights", "political support",
        "eco-park", "protest against", "youths were killed",
        "social forestry failed", "corruption in", "illegal settlement",
        "marginalized ethnic", "land tenure", "swot analysis",
        "socio-economic status", "literacy rate", "per capita",
        "journal of", "international journal", "number 2, december",
        "volume ", "benefit sharing", "sale proceeds", "apex body"
    ]
    if any(s in text_lower for s in social_signals):
        return False, "social/identity/political content"

    return True, "ok"


# ══════════════════════════════════════════════════════════════════════════
# STAGE 2 — Python knowledge extraction
# Extracts WHAT, REASON, WHERE, CONFIDENCE from the paragraph using rules.
# No LLM. Fast and consistent across any paper.
# ══════════════════════════════════════════════════════════════════════════
def stage2_extract_python(text):
    text_lower = text.lower()
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    # WHAT — find sentences where community does something specific
    community_subjects = [
        "garo", "mandi", "they ", "their ", "the community",
        "farmers", "households", "indigenous people", "the garos",
        "local people", "villagers", "tribal"
    ]
    action_verbs = [
        "use", "grow", "plant", "harvest", "collect", "cultivat",
        "practice", "follow", "apply", "prepare", "build", "make",
        "keep", "protect", "reduce", "prevent", "orient", "select",
        "broadcast", "sow", "weed", "plough", "transplant", "irrigat",
        "store", "manage", "observe", "identify", "mix", "dry",
        "process", "cook", "preserve", "extract", "depend", "rely"
    ]

    what_sentences = []
    for sent in sentences:
        sent_lower = sent.lower()
        has_subject = any(s in sent_lower for s in community_subjects)
        has_verb = any(v in sent_lower for v in action_verbs)
        if has_subject and has_verb and len(sent.split()) > 6:
            what_sentences.append(sent.strip())

    what = " ".join(what_sentences[:3]) if what_sentences else text[:300]

    # REASON — causal/purpose sentences
    reason = "not stated"
    reason_pattern = re.compile(
        r'(?:because|due to|in order to|to protect|to reduce|to prevent|'
        r'to ensure|to keep|to avoid|to increase|to maintain|'
        r'as a result of|so that|which helps|which reduces|'
        r'which prevents|for protection|in winter|in summer|'
        r'during monsoon|during rainy|during dry)[^.]{10,200}\.',
        re.IGNORECASE
    )
    match = reason_pattern.search(text)
    if match:
        reason = text[match.start():match.end()].strip()
    else:
        # Look for seasonal/climate sentences as implicit reason
        climate_words = ["winter", "summer", "rainy", "monsoon", "flood",
                         "drought", "season", "humidity", "temperature",
                         "rainfall", "storm", "wind", "fungus", "insect"]
        for sent in sentences:
            if any(w in sent.lower() for w in climate_words) and len(sent.split()) > 5:
                reason = sent.strip()
                break

    # WHERE — place names (general pattern, not paper-specific)
    where = "Not specified"
    place_pattern = re.compile(
        r'(?:in|at|near|around|from)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*'
        r'(?:\s+(?:district|upazila|division|union|village|region|area|hills|valley))?)',
        re.IGNORECASE
    )
    match = place_pattern.search(text)
    if match:
        where = match.group(1).strip()

    # Also check for Bangladesh-specific patterns
    bd_places = re.compile(
        r'(netrokona|durgapur|tangail|mymensingh|jamalpur|sherpur|sylhet|'
        r'comilla|rangamati|bandarban|khagrachhari|madhupur|bakshiganj|'
        r'fulbari|nollapara|haor|bangladesh)',
        re.IGNORECASE
    )
    bd_match = bd_places.search(text)
    if bd_match:
        s = max(0, bd_match.start() - 10)
        e = min(len(text), bd_match.end() + 30)
        where = text[s:e].strip()

    # CONFIDENCE — rule based
    confidence = "Medium"
    high_signals = ["always", "traditionally", "since time immemorial",
                    "every ", "regularly", "consistently", "all garo",
                    "all the garo", "never use chemical"]
    low_signals = ["sometimes", "occasionally", "may ", "might ",
                   "possibly", "perhaps", "inferred", "seems"]
    if any(s in text_lower for s in high_signals):
        confidence = "High"
    elif any(s in text_lower for s in low_signals):
        confidence = "Low"
    if re.search(r'\b\d+\s*(kg|cm|ha|hectare|ton|year|day|month|%|km)\b', text_lower):
        confidence = "High"

    return {
        "what": what,
        "reason": reason,
        "where": where,
        "confidence": confidence
    }


# ══════════════════════════════════════════════════════════════════════════
# STAGE 3 — LLM verification
# Short focused prompt — asks LLM to verify Python extraction is valid.
# Rejects hallucinations, social content, and non-practice paragraphs.
# This is the first LLM call — cheap and fast.
# ══════════════════════════════════════════════════════════════════════════
def stage3_verify_batch(batch):
    """Verify multiple paragraphs in a single LLM call — much faster than one-by-one."""
    items = []
    for idx, (i, paragraph, extracted) in enumerate(batch):
        items.append(f"""PARAGRAPH {idx+1} (para {i+1}):
"{paragraph[:300]}"
ACTION: {extracted['what'][:150]}""")

    combined = "\n\n".join(items)

    prompt = f"""For each paragraph below, decide if it describes a SPECIFIC ACTION the community takes related to farming, crops, plants, forest, food, water, soil, or weather.

Answer YES if: the community actively does something specific about nature, land, crops, or environment.
Answer NO if: the paragraph is about identity, history, politics, religion, dress, social structure, or what happened to them.

{combined}

Reply with exactly {len(batch)} lines, one per paragraph, in this format:
1: YES or NO — one reason
2: YES or NO — one reason
... and so on"""

    response = call_llm(prompt, timeout=120)
    results = []

    if not response:
        return [(False, "LLM failed")] * len(batch)

    lines = [l.strip() for l in response.split("\n") if l.strip()]
    verdict_lines = []
    for line in lines:
        if re.match(r'^\d+:', line):
            verdict_lines.append(line)

    for idx in range(len(batch)):
        if idx < len(verdict_lines):
            line = verdict_lines[idx]
            parts = line.split(":", 1)
            if len(parts) > 1:
                rest = parts[1].strip()
                verdict = "YES" if rest.upper().startswith("YES") else "NO"
                reason = rest[3:].strip().lstrip("—- ") if len(rest) > 3 else ""
                results.append((verdict == "YES", reason))
            else:
                results.append((False, "parse error"))
        else:
            results.append((False, "no response"))

    return results


def stage3_verify_llm(paragraph, extracted):
    prompt = f"""You are verifying if a paragraph contains real indigenous community knowledge worth preserving.

Answer YES only if ALL of these are true:
1. The paragraph describes something the Garo/Mandi community actually DOES or KNOWS
2. It relates to farming, food, forest, land, nature, or livelihood
3. The extracted WHAT below accurately describes a real practice from the paragraph

Answer NO if:
- The paragraph is about social structure, clan names, marriage, religion, dress, or politics
- The paragraph is researcher methodology, demographic data, or conclusions
- The extracted WHAT does not match what the paragraph actually says
- The paragraph is garbled or incomplete

PARAGRAPH:
\"{paragraph}\"

EXTRACTED WHAT:
{extracted['what'][:200]}

Reply in this exact format only:
VERDICT: YES or NO
REASON: one sentence"""

    response = call_llm(prompt, timeout=60)
    if not response:
        return False, "LLM failed"

    verdict, reason = "NO", ""
    for line in response.split("\n"):
        if line.strip().upper().startswith("VERDICT:"):
            verdict = line.split(":", 1)[-1].strip().upper()
        if line.strip().upper().startswith("REASON:"):
            reason = line.split(":", 1)[-1].strip()

    return "YES" in verdict, reason


# ══════════════════════════════════════════════════════════════════════════
# STAGE 4 — LLM structuring
# Takes verified extracted knowledge and structures into schema JSON.
# This is the second LLM call — focused purely on formatting.
# ══════════════════════════════════════════════════════════════════════════
def stage4_structure_llm(paragraph, extracted, examples):
    example = examples[0] if examples else {}
    old_fact = example.get("semantic_fact", "")
    if not old_fact and isinstance(example.get("semantic_facts"), list):
        old_fact = example["semantic_facts"][0] if example["semantic_facts"] else ""

    ex = json.dumps({
        "raw_text": example.get("raw_text", ""),
        "semantic_facts": [old_fact] if old_fact else [],
        "location": example.get("location", ""),
        "knowledge_type": example.get("knowledge_type", ""),
        "category": example.get("category", ""),
        "exceptions": example.get("exceptions", ""),
        "confidence_level": example.get("confidence_level", ""),
        "confidence_note": example.get("confidence_note", ""),
        "keywords": example.get("keywords", [])
    }, indent=2, ensure_ascii=False)

    prompt = f"""Output valid JSON only. No explanation, no markdown.

Community practice identified:
WHAT: {extracted['what'][:250]}
REASON: {extracted['reason'][:200]}
WHERE: {extracted['where']}
CONFIDENCE: {extracted['confidence']}

Original paragraph:
\"{paragraph}\"

Fill these JSON fields using only what is in the paragraph — do not add facts not present:
- raw_text: exact words from paragraph, do not paraphrase
- semantic_facts: array of 1-3 plain sentences — what the community does or knows
- location: from WHERE above, or "Not specified"
- knowledge_type: choose ONE exactly:
    "Traditional environmental observations"
    "Seasonal forecasting practices"
    "Agricultural adaptation strategies"
    "Local indicators of climate variability"
- category: choose ONE exactly:
    "Rain Prediction" | "Soil Assessment" | "Crop Timing" | "Flood Response"
    "Drought Response" | "Plant Use" | "Seasonal Observation" | "Farming Adaptation"
- exceptions: one sentence on limits, or "No exceptions documented in source"
- confidence_level: {extracted['confidence']}
- confidence_note: one sentence why
- keywords: 4-6 lowercase words including "mandi"

Example format:
{ex}

JSON:"""

    return call_llm(prompt, timeout=90)


# ══════════════════════════════════════════════════════════════════════════
# STAGE 5 — Python final review
# Last quality gate — pure Python, no LLM.
# Catches anything that slipped through.
# ══════════════════════════════════════════════════════════════════════════
def stage5_final_review(entry):
    raw = entry.get("raw_text", "").lower()
    facts = " ".join(entry.get("semantic_facts", [])).lower()
    location = entry.get("location", "").strip()

    # Fix placeholder location
    if location.upper() in ["WHERE", "LOCATION", "NOT STATED", "NONE", ""]:
        entry["location"] = "Not specified"

    # Reject researcher language in raw_text
    researcher_raw = [
        "this study", "the research", "further research",
        "it is recommended", "fig.", "% of the total",
        "benefit sharing", "sale proceeds", "apex body",
        "swot analysis", "gathered facts about",
        "debunking the myths", "i also ", "my interviews",
        "i took ", "i consider", "i found ", "i observed "
    ]
    for s in researcher_raw:
        if s in raw:
            return False, f"researcher language: '{s}'"

    # Reject researcher language in semantic_facts
    researcher_facts = [
        "researchers found", "study reveals", "study assesses",
        "this article", "it is recommended", "further research"
    ]
    for s in researcher_facts:
        if s in facts:
            return False, f"researcher language in facts: '{s}'"

    # Must have community subject
    community = ["garo", "mandi", "they ", "their ", "community",
                 "tribe", "farmers", "households"]
    if not any(s in raw for s in community):
        return False, "no community subject"

    # semantic_facts must be meaningful
    if entry.get("semantic_facts"):
        for fact in entry["semantic_facts"]:
            if len(fact.split()) < 6:
                return False, "semantic_fact too short"

    return True, "ok"


# ══════════════════════════════════════════════════════════════════════════
# Validation
# ══════════════════════════════════════════════════════════════════════════
def validate_entry(entry):
    valid_knowledge_types = [
        "Traditional environmental observations",
        "Seasonal forecasting practices",
        "Agricultural adaptation strategies",
        "Local indicators of climate variability"
    ]
    valid_categories = [
        "Rain Prediction", "Soil Assessment", "Crop Timing",
        "Flood Response", "Drought Response", "Plant Use",
        "Seasonal Observation", "Farming Adaptation"
    ]

    # Migrate old semantic_fact
    if "semantic_fact" in entry and "semantic_facts" not in entry:
        entry["semantic_facts"] = [entry.pop("semantic_fact")]
    elif "semantic_fact" in entry:
        entry.pop("semantic_fact")
    if isinstance(entry.get("semantic_facts"), str):
        entry["semantic_facts"] = [entry["semantic_facts"]]

    required = ["raw_text", "semantic_facts", "location", "knowledge_type",
                "category", "exceptions", "confidence_level", "confidence_note", "keywords"]
    for f in required:
        if f not in entry:
            return False, f"Missing field: {f}"

    if not entry.get("semantic_facts") or not any(f.strip() for f in entry["semantic_facts"]):
        return False, "Empty semantic_facts"

    # knowledge_type — case insensitive + fix Plant Use confusion
    if entry["knowledge_type"] not in valid_knowledge_types:
        # If llama puts Plant Use as knowledge_type, default to most common valid type
        if entry["knowledge_type"].lower().strip() in ["plant use", "farming adaptation",
            "seasonal observation", "flood response", "crop timing",
            "rain prediction", "soil assessment", "drought response"]:
            entry["knowledge_type"] = "Agricultural adaptation strategies"
        else:
            matched = next((v for v in valid_knowledge_types
                            if entry["knowledge_type"].lower().strip() == v.lower()), None)
            if matched:
                entry["knowledge_type"] = matched
            else:
                return False, f"Invalid knowledge_type: {entry['knowledge_type']}"

    # category — case insensitive
    if entry["category"] not in valid_categories:
        matched = next((v for v in valid_categories
                        if entry["category"].lower().strip() == v.lower()), None)
        if matched:
            entry["category"] = matched
        else:
            return False, f"Invalid category: {entry['category']}"

    # Confidence
    conf = entry.get("confidence_level", "").strip()
    if conf not in ["High", "Medium", "Low"]:
        entry["confidence_level"] = next(
            (l for l in ["High", "Medium", "Low"] if conf.lower().startswith(l.lower())), "Low"
        )

    if not entry.get("confidence_note", "").strip():
        entry["confidence_note"] = "Stated in source."

    if len(entry["raw_text"].split()) < 10:
        return False, "raw_text too short"

    for s in ["et al.", "doi:", "http", " pp.", "found that",
              "reported that", "issn", "university press", "dhaka:"]:
        if s in entry["raw_text"].lower():
            return False, f"Citation signal in raw_text: '{s}'"

    if not entry.get("location", "").strip():
        entry["location"] = "Not specified"

    vague = ["study assesses", "research focuses", "findings demonstrate",
             "this article explores", "researchers found"]
    facts_lower = " ".join(entry["semantic_facts"]).lower()
    for s in vague:
        if s in facts_lower:
            return False, f"Vague semantic_facts: '{s}'"

    if isinstance(entry["keywords"], str):
        entry["keywords"] = [k.strip() for k in entry["keywords"].split(",")]
    if not entry["keywords"]:
        entry["keywords"] = ["mandi", "bangladesh"]
    if "mandi" not in [k.lower() for k in entry["keywords"]]:
        entry["keywords"].append("mandi")

    exc = entry.get("exceptions", "")
    if exc in [[], "", None, "not applicable", "NOT_APPLICABLE", "not_applicable"]:
        entry["exceptions"] = "No exceptions documented in source"
    elif isinstance(exc, list):
        entry["exceptions"] = " ".join(exc)

    for old in ["standardized_statement", "semantic_fact", "context_of_use",
                "action_taken", "cultural_notes"]:
        entry.pop(old, None)

    return True, "OK"


# ── Assign ID ──────────────────────────────────────────────────────────────
def assign_id(entry, existing_entries):
    existing_ids = {e.get("id", "") for e in existing_entries}
    counter = len(existing_entries) + 1
    new_id = f"GM-AUTO-{counter:03d}"
    while new_id in existing_ids:
        counter += 1
        new_id = f"GM-AUTO-{counter:03d}"
    entry["id"] = new_id
    return entry


# ══════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# Stage 1  — Python keyword filter         (no LLM)
# Stage 1b — Python quality check          (no LLM)
# Stage 2  — Python knowledge extraction   (no LLM)
# Stage 3  — LLM verification              (1 LLM call — short)
# Stage 4  — LLM structuring               (1 LLM call — focused)
# Stage 5  — Python final review           (no LLM)
# ══════════════════════════════════════════════════════════════════════════
def extract_from_paragraphs(paragraphs, source_citation, source_location,
                             dataset_path="dataset/knowledge.json"):
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            existing = json.loads(f.read().strip() or "[]")
    except:
        existing = []

    examples = load_examples(dataset_path)
    new_entries = []

    # Stage 1 — keyword filter
    s1 = [(i, p) for i, p in enumerate(paragraphs)
          if len(p.split()) >= 15 and stage1_keyword_filter(p)]
    print(f"Stage 1  — keyword filter:      {len(s1):3} passed / {len(paragraphs) - len(s1):3} rejected")

    # Stage 1b — quality check
    s1b = []
    for i, p in s1:
        ok, reason = stage1b_quality_check(p)
        if ok:
            s1b.append((i, p))
    print(f"Stage 1b — quality check:       {len(s1b):3} passed / {len(s1) - len(s1b):3} rejected")

    # Stage 2 — Python extraction
    s2 = []
    for i, p in s1b:
        extracted = stage2_extract_python(p)
        s2.append((i, p, extracted))
    print(f"Stage 2  — Python extraction:   {len(s2):3} paragraphs ready")

    # Stage 3 — LLM verification (batched — 6 paragraphs per call)
    print(f"Stage 3  — LLM verification:    checking {len(s2)} paragraphs in batches...")
    s3 = []
    batch_size = 6
    for batch_start in range(0, len(s2), batch_size):
        batch = s2[batch_start:batch_start + batch_size]
        results = stage3_verify_batch(batch)
        for (i, p, extracted), (ok, reason) in zip(batch, results):
            if ok:
                s3.append((i, p, extracted))
            else:
                print(f"  ✗ paragraph {i+1} — rejected ({reason})")
    print(f"Stage 3  — LLM verification:    {len(s3):3} passed / {len(s2) - len(s3):3} rejected\n")

    # Stage 4 — LLM structuring + Stage 5 review
    print(f"Stage 4  — LLM structuring:     extracting {len(s3)} entries...\n")
    for idx, (i, paragraph, extracted) in enumerate(s3):
        print(f"[{idx+1}/{len(s3)}] Paragraph {i+1}...")
        try:
            structured = stage4_structure_llm(paragraph, extracted, examples)
            if not structured:
                print(f"  → Failed, skipping")
                continue

            entry = json.loads(structured.replace("```json", "").replace("```", "").strip())
            entry["source"] = {"citation": source_citation, "page": f"paragraph {i+1}"}

            valid, reason = validate_entry(entry)
            if not valid:
                print(f"  → Invalid: {reason}")
                continue

            keep, reason = stage5_final_review(entry)
            if not keep:
                print(f"  → Stage 5 rejected: {reason}")
                continue

            dup, dup_id = is_duplicate(entry, existing + new_entries)
            if dup:
                print(f"  → Duplicate of {dup_id}, skipping")
                continue

            entry = assign_id(entry, existing + new_entries)
            new_entries.append(entry)
            print(f"  → Extracted: {entry['id']} | {entry['category']} | {entry['confidence_level']}")

        except json.JSONDecodeError:
            print(f"  → Could not parse JSON, skipping")
        except Exception as e:
            print(f"  → Error: {e}")

    print(f"\n{'='*50}")
    if new_entries:
        updated = existing + new_entries
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(updated, f, indent=2, ensure_ascii=False)
        print(f"Done. Added {len(new_entries)} new entries.")
        print(f"Dataset now has {len(updated)} total entries.")
    else:
        print("No valid entries found.")

    return new_entries