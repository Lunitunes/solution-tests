"""Schema validation for extracted knowledge entries."""

import re

ALLOWED_KNOWLEDGE_TYPES = {
    "Traditional environmental observations",
    "Seasonal forecasting practices",
    "Agricultural adaptation strategies",
    "Local indicators of climate variability",
}

ALLOWED_CATEGORIES = {
    "Rain Prediction",
    "Soil Assessment",
    "Crop Timing",
    "Flood Response",
    "Drought Response",
    "Plant Use",
    "Seasonal Observation",
    "Farming Adaptation",
}

REQUIRED_FIELDS = [
    "id", "raw_text", "semantic_facts", "location",
    "knowledge_type", "category", "exceptions", "confidence_level",
    "confidence_note", "source", "keywords",
]

_CONF_PATTERN = re.compile(r"^(High|Medium|Low)(?:\s+.+)?$")


def validate_entry(entry: dict) -> list[dict]:
    """Return a list of error dicts. An empty list means the entry is valid."""
    entry_id = entry.get("id", "?")
    validation_errors = []

    for field in REQUIRED_FIELDS:
        if field not in entry:
            validation_errors.append({
                "entry_id": entry_id,
                "field": field,
                "error": "missing field",
            })

    if "knowledge_type" in entry and entry["knowledge_type"] not in ALLOWED_KNOWLEDGE_TYPES:
        validation_errors.append({
            "entry_id": entry_id,
            "field": "knowledge_type",
            "error": f"invalid value '{entry['knowledge_type']}'",
        })

    if "category" in entry and entry["category"] not in ALLOWED_CATEGORIES:
        validation_errors.append({
            "entry_id": entry_id,
            "field": "category",
            "error": f"invalid value '{entry['category']}'",
        })

    if "confidence_level" in entry:
        if not _CONF_PATTERN.match(str(entry["confidence_level"])):
            validation_errors.append({
                "entry_id": entry_id,
                "field": "confidence_level",
                "error": "must be High, Medium, or Low",
            })

    if "semantic_facts" in entry:
        facts = entry["semantic_facts"]
        if not isinstance(facts, list) or not facts or not all(str(f).strip() for f in facts):
            validation_errors.append({
                "entry_id": entry_id,
                "field": "semantic_facts",
                "error": "must be a non-empty list of text facts",
            })

    if "confidence_note" in entry and not str(entry["confidence_note"]).strip():
        validation_errors.append({
            "entry_id": entry_id,
            "field": "confidence_note",
            "error": "empty",
        })

    if "source" in entry:
        source = entry["source"]
        if not isinstance(source, dict):
            validation_errors.append({
                "entry_id": entry_id,
                "field": "source",
                "error": "must be an object",
            })
        else:
            for source_field in ("citation", "page"):
                if source_field not in source:
                    validation_errors.append({
                        "entry_id": entry_id,
                        "field": f"source.{source_field}",
                        "error": "missing",
                    })

    if "keywords" in entry:
        keywords = entry["keywords"]
        if not isinstance(keywords, list):
            validation_errors.append({
                "entry_id": entry_id,
                "field": "keywords",
                "error": "must be a list",
            })
        elif not (4 <= len(keywords) <= 6):
            validation_errors.append({
                "entry_id": entry_id,
                "field": "keywords",
                "error": f"must have 4-6 items, got {len(keywords)}",
            })

    return validation_errors
