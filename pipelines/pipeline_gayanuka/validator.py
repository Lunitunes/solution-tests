# validator.py
import json
from pipelines.pipeline_gayanuka.config import EXISTING_DATASET


def load_existing_entries():
    """Load existing dataset"""
    with open(EXISTING_DATASET, "r") as f:
        return json.load(f)


def is_duplicate(new_entry, existing_entries):
    """Check if entry already exists in dataset"""
    new_fact = new_entry.get("semantic_fact", "").lower()

    for existing in existing_entries:
        existing_fact = existing.get("semantic_fact", "").lower()

        # Check if facts are too similar
        new_words = set(new_fact.split())
        existing_words = set(existing_fact.split())

        if len(new_words) == 0:
            continue

        overlap = len(new_words & existing_words) / len(new_words)

        if overlap > 0.7:
            return True, existing["id"]

    return False, None


def validate_entry(entry):
    """Check if entry has all required fields"""
    required_fields = [
        "id", "raw_text", "semantic_fact", "location",
        "knowledge_type", "category", "exceptions",
        "confidence_level", "confidence_note", "source", "keywords"
    ]

    missing = []
    for field in required_fields:
        if field not in entry or not entry[field]:
            missing.append(field)

    return missing


def generate_new_id(existing_entries, category_prefix):
    """Generate next available ID"""
    existing_ids = [e["id"] for e in existing_entries]

    counter = 1
    while True:
        new_id = f"{category_prefix}-{counter}"
        if new_id not in existing_ids:
            return new_id
        counter += 1


def validate_all_entries(new_entries):
    """Validate all new entries against existing dataset"""
    print("Validating new entries...")

    existing = load_existing_entries()

    approved = []
    flagged = []
    duplicates = []

    for entry in new_entries:
        issues = []

        # Check required fields
        missing = validate_entry(entry)
        if missing:
            issues.append(f"Missing fields: {missing}")

        # Check for duplicates
        is_dup, dup_id = is_duplicate(entry, existing)
        if is_dup:
            duplicates.append({
                "entry": entry,
                "duplicate_of": dup_id
            })
            continue

        # Check semantic_fact is not empty or vague
        if len(entry.get("semantic_fact", "")) < 30:
            issues.append("semantic_fact too short or vague")

        # Check raw_text is not too long
        if len(entry.get("raw_text", "")) > 500:
            issues.append("raw_text too long")

        if issues:
            flagged.append({
                "entry": entry,
                "issues": issues
            })
        else:
            approved.append(entry)

    print(f"Approved: {len(approved)}")
    print(f"Flagged for review: {len(flagged)}")
    print(f"Duplicates removed: {len(duplicates)}")

    return approved, flagged, duplicates