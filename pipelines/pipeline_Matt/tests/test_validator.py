from src.validator import validate_entry

VALID_ENTRY = {
    "id": "MK-CL-001",
    "raw_text": "Mandi farmers observe soil colour before selecting a planting site.",
    "semantic_facts": [
        "Mandi farmers observe soil colour before selecting a planting site."
    ],
    "location": "not documented in source",
    "knowledge_type": "Traditional environmental observations",
    "category": "Soil Assessment",
    "exceptions": "",
    "confidence_level": "High",
    "confidence_note": "stated as a consistent practice in the source text",
    "source": {
        "citation": "sample.txt",
        "page": "page not available",
    },
    "keywords": ["soil", "farming", "traditional", "observation"],
}


def test_valid_entry_has_no_errors():
    assert validate_entry(VALID_ENTRY) == []


def test_missing_field_raises_error():
    entry = {k: v for k, v in VALID_ENTRY.items() if k != "category"}
    errors = validate_entry(entry)
    assert any(e["field"] == "category" for e in errors)


def test_invalid_knowledge_type():
    entry = {**VALID_ENTRY, "knowledge_type": "Made Up Type"}
    errors = validate_entry(entry)
    assert any(e["field"] == "knowledge_type" for e in errors)


def test_invalid_category():
    entry = {**VALID_ENTRY, "category": "Not A Category"}
    errors = validate_entry(entry)
    assert any(e["field"] == "category" for e in errors)


def test_confidence_level_must_be_known_level():
    entry = {**VALID_ENTRY, "confidence_level": "Very High"}
    errors = validate_entry(entry)
    assert any(e["field"] == "confidence_level" for e in errors)


def test_confidence_level_valid_formats():
    for level in ("High", "Medium", "Low"):
        entry = {**VALID_ENTRY, "confidence_level": level}
        assert validate_entry(entry) == [], f"Should accept: {level}"


def test_empty_semantic_facts_is_invalid():
    entry = {**VALID_ENTRY, "semantic_facts": []}
    errors = validate_entry(entry)
    assert any(e["field"] == "semantic_facts" for e in errors)


def test_empty_confidence_note_is_invalid():
    entry = {**VALID_ENTRY, "confidence_note": "   "}
    errors = validate_entry(entry)
    assert any(e["field"] == "confidence_note" for e in errors)


def test_source_must_be_dict():
    entry = {**VALID_ENTRY, "source": "some string"}
    errors = validate_entry(entry)
    assert any(e["field"] == "source" for e in errors)


def test_source_missing_subfield():
    entry = {**VALID_ENTRY, "source": {"citation": "x"}}
    errors = validate_entry(entry)
    assert any("source.page" in e["field"] for e in errors)


def test_keywords_must_have_4_to_6_items():
    entry = {**VALID_ENTRY, "keywords": ["soil", "farm"]}
    errors = validate_entry(entry)
    assert any(e["field"] == "keywords" for e in errors)


def test_keywords_7_items_is_invalid():
    entry = {**VALID_ENTRY, "keywords": ["a", "b", "c", "d", "e", "f", "g"]}
    errors = validate_entry(entry)
    assert any(e["field"] == "keywords" for e in errors)


def test_keywords_4_items_is_valid():
    entry = {**VALID_ENTRY, "keywords": ["soil", "farm", "season", "crop"]}
    assert validate_entry(entry) == []


def test_all_valid_knowledge_types_accepted():
    types = [
        "Traditional environmental observations",
        "Seasonal forecasting practices",
        "Agricultural adaptation strategies",
        "Local indicators of climate variability",
    ]
    for kt in types:
        entry = {**VALID_ENTRY, "knowledge_type": kt}
        assert validate_entry(entry) == [], f"Should accept: {kt}"


def test_all_valid_categories_accepted():
    cats = [
        "Rain Prediction", "Soil Assessment", "Crop Timing", "Flood Response",
        "Drought Response", "Plant Use", "Seasonal Observation", "Farming Adaptation",
    ]
    for cat in cats:
        entry = {**VALID_ENTRY, "category": cat}
        assert validate_entry(entry) == [], f"Should accept: {cat}"
