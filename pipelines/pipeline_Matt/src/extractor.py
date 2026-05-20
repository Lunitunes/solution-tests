"""
Mock LLM extractor.

In mock mode, assigns structured fields via keyword heuristics rather than
calling a real language model. Swap extract_entry() for a real LLM call in 
a later LLM-integration iteration.
"""

import re

KNOWLEDGE_TYPES = [
    "Traditional environmental observations",
    "Seasonal forecasting practices",
    "Agricultural adaptation strategies",
    "Local indicators of climate variability",
]

CATEGORIES = [
    "Rain Prediction",
    "Soil Assessment",
    "Crop Timing",
    "Flood Response",
    "Drought Response",
    "Plant Use",
    "Seasonal Observation",
    "Farming Adaptation",
]

_CATEGORY_SIGNALS: list[tuple[str, list[str]]] = [
    ("Flood Response",      ["flood", "inundat", "waterlog", "submerge"]),
    ("Drought Response",    ["drought", "dry season", "water scarc", "lack of rain"]),
    ("Rain Prediction",     ["rain", "rainfall", "predict rain", "cloud", "thunder"]),
    ("Crop Timing",         ["sow", "planting schedule", "when to plant", "harvest time"]),
    ("Plant Use",           ["medicinal", "herb", "tree species", "shrub", "plant use"]),
    ("Farming Adaptation",  ["adapt", "new practice", "cope with", "change practice"]),
    ("Soil Assessment",     ["soil", "earthworm", "clay", "loam", "sandy soil", "fertile"]),
    ("Seasonal Observation",["season", "monsoon", "annual", "flowering", "cultivat", "seed"]),
]

_TYPE_SIGNALS: list[tuple[str, list[str]]] = [
    ("Seasonal forecasting practices", [
        "forecast", "predict", "sign of rain", "early indicator",
    ]),
    ("Agricultural adaptation strategies", [
        "adapt", "shift crop", "new variety", "cope with",
    ]),
    ("Local indicators of climate variability", [
        "indicator", "signal", "sign", "notice", "observe change",
    ]),
]

# Explicit observe/indicator signals
_OBSERVE_SIGNALS = [
    "observe", "observ", "noticed", "respond", "when they see", "when it",
    "indicator", "sign", "signal",
]

# Environmental condition signals — a chunk mentioning one of these has a natural trigger
_ENV_TRIGGER_SIGNALS = [
    "rainfall", "rain", "flood", "drought", "soil", "season", "monsoon",
    "weather", "temperature", "moisture", "river level", "cloud", "wind",
]

# Action signals — indicates a practical farming/land-use response
_ACTION_SIGNALS = [
    "plant", "sow", "harvest", "cultivat", "adapt", "prepare",
    "store seed", "store crop", "move crop", "shift crop",
    "apply", "decide", "choose", "select field", "practice",
]

_KEYWORD_POOL = [
    "rainfall", "rain", "monsoon", "flood", "drought", "soil", "crop", "crops",
    "season", "seasonal", "plant", "plants", "farming", "harvest", "seed", "seeds",
    "elder", "traditional", "agriculture", "water", "jhum", "cultivation",
    "prediction", "indicator", "adaptation", "climate", "weather", "environment",
    "land", "forest", "tree", "shrub", "earthworm", "moisture", "river",
]


def _pick_signal_label(text: str, signals: list[tuple[str, list[str]]], default: str) -> str:
    normalized_text = text.lower()
    for label, keywords in signals:
        for keyword in keywords:
            if re.search(r'\b' + re.escape(keyword), normalized_text):
                return label
    return default


def _confidence_level(text: str) -> str:
    normalized_text = text.lower()
    high_signals = ["always", "every year", "traditionally", "generations", "consistently"]
    medium_signals = ["usually", "often", "generally", "tend to", "most years"]
    if any(k in normalized_text for k in high_signals):
        return "High"
    if any(k in normalized_text for k in medium_signals):
        return "Medium"
    return "Low"


def _confidence_note(level: str) -> str:
    notes = {
        "High": "stated as a consistent or traditional practice in the source text",
        "Medium": "stated as a common practice without explicit corroboration",
        "Low": "single mention without corroboration",
    }
    return notes.get(level, "single mention without corroboration")


def _observe_and_respond(text: str) -> bool:
    """
    Return True if the text describes an observe-and-respond pattern.
    Detects explicit observe signals, or the combination of an environmental
    trigger with a practical farming/land-use action.
    """
    normalized_text = text.lower()
    if any(keyword in normalized_text for keyword in _OBSERVE_SIGNALS):
        return True
    has_environmental_trigger = any(
        keyword in normalized_text for keyword in _ENV_TRIGGER_SIGNALS
    )
    has_practical_response = any(keyword in normalized_text for keyword in _ACTION_SIGNALS)
    return has_environmental_trigger and has_practical_response


def _extract_keywords(text: str) -> list[str]:
    normalized_text = text.lower()
    keywords = [
        keyword for keyword in _KEYWORD_POOL
        if re.search(r'\b' + re.escape(keyword), normalized_text)
    ][:6]
    while len(keywords) < 4:
        keywords.append("indigenous knowledge")
    return keywords


def _entry_id(entry_number: int) -> str:
    return f"MK-CL-{entry_number:03d}"


def entry_id(entry_number: int) -> str:
    return _entry_id(entry_number)


def extract_entry(chunk: dict, source_document: str, entry_number: int) -> dict:
    """Return a structured knowledge entry dict (mock transformer mode).

    For progressive-filter candidates, anchor_text is the evidence source and
    context_text is only used for source/location clarification.
    When comparison metadata is present (from 05_candidate_comparison), its
    suggested_category, suggested_knowledge_type, and confidence_hint are used
    as hints before falling back to keyword heuristics.
    """
    text = chunk.get("anchor_text") or chunk["text"]
    context = chunk.get("context_text") or chunk.get("supporting_context") or ""
    comparison = chunk.get("comparison", {})

    suggested_category = comparison.get("suggested_category", "")
    category = (
        suggested_category if suggested_category in CATEGORIES
        else _pick_signal_label(text, _CATEGORY_SIGNALS, "Seasonal Observation")
    )

    suggested_type = comparison.get("suggested_knowledge_type", "")
    knowledge_type = (
        suggested_type if suggested_type in KNOWLEDGE_TYPES
        else _pick_signal_label(text, _TYPE_SIGNALS, "Traditional environmental observations")
    )

    confidence = _confidence_level(text)
    if confidence == "Low" and comparison.get("confidence_hint") == "high":
        confidence = "Medium"

    keywords = _extract_keywords(text)

    return {
        "id":                    _entry_id(entry_number),
        "raw_text":              text,
        "semantic_facts":        [_semantic_fact(text)],
        "location":              _infer_location(f"{text} {context}"),
        "knowledge_type":        knowledge_type,
        "category":              category,
        "exceptions":            _infer_exceptions(context),
        "confidence_level":      confidence,
        "confidence_note":       _confidence_note(confidence),
        "source": {
            "citation": chunk.get("source_document") or source_document,
            "page":     chunk.get("page", "page not available"),
        },
        "keywords": keywords,
    }


def _semantic_fact(text: str) -> str:
    """Create a simple self-contained fact from anchor evidence only."""
    stripped = text.strip()
    if re.search(r"\b(Garo|Mandi)\b", stripped, flags=re.IGNORECASE):
        return stripped
    if _observe_and_respond(stripped):
        return f"Garo/Mandi farmers use this practice or observation: {stripped}"
    return stripped


def _infer_location(text: str) -> str:
    lower = text.lower()
    if "netrokona" in lower and "bangladesh" in lower:
        if "durgapur" in lower:
            return "Durgapur, Netrokona, Bangladesh"
        return "Netrokona, Bangladesh"
    if "bangladesh" in lower:
        return "Bangladesh"
    return "not documented in source"


def _infer_exceptions(context: str) -> str:
    lower = context.lower()
    if "landless" in lower or "losing access" in lower or "land access" in lower:
        return (
            "Source context notes land access pressure, so the practice may be at risk "
            "where access to traditional land is lost."
        )
    return ""
