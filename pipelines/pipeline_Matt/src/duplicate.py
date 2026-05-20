"""Near-duplicate detection using Jaccard similarity on word sets."""


def _jaccard(text_a: str, text_b: str) -> float:
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def find_duplicates(entries: list[dict], threshold: float = 0.7) -> list[dict]:
    """
    Compare every pair of accepted entries.
    Return pairs whose Jaccard content similarity >= threshold.
    """
    duplicate_candidates = []
    for first_index in range(len(entries)):
        first_entry = entries[first_index]
        for second_index in range(first_index + 1, len(entries)):
            second_entry = entries[second_index]
            similarity_score = _jaccard(
                _entry_text(first_entry),
                _entry_text(second_entry),
            )
            if similarity_score >= threshold:
                duplicate_candidates.append({
                    "entry_id_a":       first_entry["id"],
                    "entry_id_b":       second_entry["id"],
                    "similarity_score": round(similarity_score, 4),
                    "method":           "jaccard",
                })
    return duplicate_candidates


def _entry_text(entry: dict) -> str:
    if entry.get("standardized_statement"):
        return entry["standardized_statement"]
    if entry.get("semantic_facts"):
        return " ".join(entry["semantic_facts"])
    return entry.get("raw_text", "")
