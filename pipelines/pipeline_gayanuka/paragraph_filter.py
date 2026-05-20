# paragraph_filter.py
from pipelines.pipeline_gayanuka.config import (
    MANDI_KEYWORDS, CLIMATE_KEYWORDS,
    SKIP_SECTIONS, MIN_SCORE
)


def should_skip_section(text):
    """Check if paragraph is from a section we should skip"""
    text_lower = text.lower()
    for section in SKIP_SECTIONS:
        if section in text_lower[:100]:
            return True
    return False


def score_paragraph(text):
    """
    Score paragraph against 5 guideline criteria
    Returns score out of 5
    """
    text_lower = text.lower()
    score = 0
    reasons = []

    # Criterion 1 — Is it about Mandi/Garo specifically?
    if any(kw in text_lower for kw in MANDI_KEYWORDS):
        score += 1
        reasons.append("mentions Mandi/Garo")

    # Criterion 2 — Is it climate/environment related?
    if any(kw in text_lower for kw in CLIMATE_KEYWORDS):
        score += 1
        reasons.append("climate/environment related")

    # Criterion 3 — Is it observational?
    observational_words = [
        "observe", "notice", "use", "practice", "collect",
        "grow", "cultivate", "catch", "plant", "harvest",
        "dig", "build", "make", "store", "said", "reported",
        "found", "showed", "traditional", "indigenous"
    ]
    if any(w in text_lower for w in observational_words):
        score += 1
        reasons.append("observational/experiential")

    # Criterion 4 — Is it specific enough?
    # Must have at least 150 characters and mention something concrete
    concrete_words = [
        "percent", "%", "rice", "paddy", "fish", "leaf",
        "leaves", "bamboo", "net", "drain", "wall", "pond",
        "river", "rain", "flood", "drought", "crop", "seed",
        "harvest", "season", "month", "temperature", "water"
    ]
    if len(text) > 150 and any(w in text_lower for w in concrete_words):
        score += 1
        reasons.append("specific and concrete")

    # Criterion 5 — Not methodology or academic framing
    academic_words = [
        "this study aims", "this paper", "we conducted",
        "the objective", "research methodology", "sample size",
        "questionnaire", "hypothesis", "statistically",
        "pearson correlation", "chi-square", "p-value"
    ]
    if not any(w in text_lower for w in academic_words):
        score += 1
        reasons.append("not methodology/academic framing")

    return score, reasons


def filter_paragraphs(paragraphs):
    """Filter paragraphs and return only relevant ones"""
    print("Filtering paragraphs...")

    filtered = []
    skipped_section = 0
    low_score = 0

    for para in paragraphs:
        text = para["text"]

        # Skip methodology/intro sections
        if should_skip_section(text):
            skipped_section += 1
            continue

        # Score the paragraph
        score, reasons = score_paragraph(text)

        if score >= MIN_SCORE:
            filtered.append({
                "page_num": para["page_num"],
                "text": text,
                "score": score,
                "reasons": reasons
            })
        else:
            low_score += 1

    print(f"Kept: {len(filtered)} paragraphs")
    print(f"Skipped (wrong section): {skipped_section}")
    print(f"Skipped (low score): {low_score}")

    return filtered