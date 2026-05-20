from src.extractor import extract_entry, KNOWLEDGE_TYPES, CATEGORIES

FLOOD_CHUNK = {
    "chunk_index": 0,
    "text": (
        "During flood seasons, Garo families move their seed stock to elevated "
        "storage structures. This practice, learned from elders and passed down "
        "through generations, ensures crop continuity when fields are submerged."
    ),
}

RAIN_CHUNK = {
    "chunk_index": 1,
    "text": (
        "Mandi farmers predict rainfall by observing when the crimson-breasted "
        "barbet calls before dawn. Rain typically follows within two to three days."
    ),
}


def test_returns_all_required_fields():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    required = [
        "id", "raw_text", "semantic_facts", "location",
        "knowledge_type", "category", "exceptions", "confidence_level",
        "confidence_note", "source", "keywords",
    ]
    for field in required:
        assert field in entry, f"missing field: {field}"


def test_id_format():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    assert entry["id"] == "MK-CL-001"


def test_id_sequential():
    e1 = extract_entry(FLOOD_CHUNK, "doc.txt", 1)
    e2 = extract_entry(RAIN_CHUNK, "doc.txt", 2)
    assert e1["id"] == "MK-CL-001"
    assert e2["id"] == "MK-CL-002"


def test_knowledge_type_is_valid():
    entry = extract_entry(RAIN_CHUNK, "test.txt", 1)
    assert entry["knowledge_type"] in KNOWLEDGE_TYPES


def test_category_is_valid():
    entry = extract_entry(RAIN_CHUNK, "test.txt", 1)
    assert entry["category"] in CATEGORIES


def test_flood_chunk_category():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    assert entry["category"] == "Flood Response"


def test_confidence_level_format():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    assert entry["confidence_level"] in ("High", "Medium", "Low")


def test_source_has_required_keys():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    src = entry["source"]
    assert isinstance(src, dict)
    assert "citation" in src
    assert "page" in src


def test_source_fallbacks_used_when_no_metadata():
    entry = extract_entry(FLOOD_CHUNK, "doc.txt", 1)
    assert entry["source"]["page"] == "page not available"


def test_keywords_length():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    kw = entry["keywords"]
    assert isinstance(kw, list)
    assert 4 <= len(kw) <= 6


def test_semantic_facts_is_list():
    entry = extract_entry(RAIN_CHUNK, "test.txt", 1)
    assert isinstance(entry["semantic_facts"], list)
    assert entry["semantic_facts"]


def test_exceptions_empty_when_not_supported():
    chunk = {
        "chunk_index": 5,
        "text": (
            "Garo farmers traditionally store seeds from the most productive "
            "plants of each harvest season for use the following year."
        ),
    }
    entry = extract_entry(chunk, "test.txt", 1)
    assert entry["exceptions"] == ""


def test_no_old_fields_present():
    entry = extract_entry(FLOOD_CHUNK, "test.txt", 1)
    assert "content" not in entry
    assert "raw_chunk" not in entry
    assert "confidence" not in entry
    assert "tacit_knowledge" not in entry
    assert "community" not in entry
    assert "standardized_statement" not in entry
    assert "context_of_use" not in entry
    assert "action_taken" not in entry


def test_candidate_uses_anchor_text_not_context_text():
    chunk = {
        "candidate_id": "c001::cand001",
        "text": "Anchor fallback should not be needed.",
        "anchor_text": "Mandi farmers plant crops after the first monsoon rains arrive.",
        "context_text": "This context sentence mentions unrelated household demographics.",
        "page": "4",
        "source_document": "sample.pdf",
    }
    entry = extract_entry(chunk, "sample.pdf", 1)
    assert entry["raw_text"] == chunk["anchor_text"]
    assert entry["source"]["page"] == "4"


def test_context_can_supply_supported_exception():
    chunk = {
        "chunk_index": 0,
        "text": "Garo farmers protect tilla slopes with hedges.",
        "context_text": "Garos are increasingly landless and losing access to traditional land.",
    }
    entry = extract_entry(chunk, "test.txt", 1)
    assert "land access" in entry["exceptions"]
