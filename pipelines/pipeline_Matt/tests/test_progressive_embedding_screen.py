import numpy as np

from src.embedding_screen import EmbeddingScreenConfig, progressive_screen_chunks


class FakeModel:
    def __init__(self, scores: dict[str, float]):
        self.scores = scores

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=True, batch_size=32):
        return np.array([[self.scores.get(text, 0.0)] for text in texts], dtype=np.float32)


class FakeIndex:
    def search(self, embeddings, top_k):
        scores = embeddings[:, [0]]
        indices = np.zeros_like(scores, dtype=np.int64)
        return scores, indices


def _chunk(chunk_id: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "source_document": "sample.pdf",
        "page": "4",
        "file_type": "pdf",
        "text": text,
    }


def test_progressive_filter_creates_anchor_context_candidates():
    clean = (
        "Mandi farmers observe rainfall patterns before sowing crops every year. "
        "They adjust planting when monsoon rain is delayed."
    )
    mixed = (
        "The survey used questionnaires and descriptive statistics. "
        "Slopes around the tilla land are protected by raising hedges which also reduce the velocity of the water reaching the plain land. "
        "The article then reports household demographics."
    )
    methodology = (
        "Materials and methods describe respondent selection, sample size, questionnaire design, "
        "and statistical analysis using SPSS software."
    )
    references = "References Uddin MS 2017. Journal article. doi:10.0000/example https://example.org"
    background = "Bangladesh has many districts and diverse communities with varied cultural histories."

    chunks = [
        _chunk("c001", clean),
        _chunk("c002", mixed),
        _chunk("c003", methodology),
        _chunk("c004", references),
        _chunk("c005", background),
    ]
    scores = {
        clean: 0.72,
        "Mandi farmers observe rainfall patterns before sowing crops every year.": 0.70,
        "They adjust planting when monsoon rain is delayed.": 0.60,
        mixed: 0.56,
        "The survey used questionnaires and descriptive statistics.": 0.15,
        "Slopes around the tilla land are protected by raising hedges which also reduce the velocity of the water reaching the plain land.": 0.67,
        "The article then reports household demographics.": 0.20,
        methodology: 0.20,
        background: 0.18,
    }
    records = [{
        "embedding_id": "MK-NF-002__SF001",
        "parent_id": "MK-NF-002",
        "text": "Garo farmers plant hedges around tilla slopes to slow water flow.",
        "category": "Flood Response",
        "knowledge_type": "Agricultural adaptation strategies",
        "source": {"citation": "manual", "page": "4"},
    }]

    candidates, rejected, metrics = progressive_screen_chunks(
        chunks,
        FakeModel(scores),
        FakeIndex(),
        records,
        EmbeddingScreenConfig(top_k=1),
    )

    assert len(candidates) == 2
    assert any(candidate["source_chunk_id"] == "c002" for candidate in candidates)
    mixed_candidate = next(candidate for candidate in candidates if candidate["source_chunk_id"] == "c002")
    assert mixed_candidate["anchor_sentence_ids"] == ["s002"]
    assert mixed_candidate["context_sentence_ids"] == ["s001", "s003"]
    assert mixed_candidate["best_anchor_score"] == 0.67
    assert mixed_candidate["filter_type"] == "progressive_anchor_context"

    reasons = {record["reason"] for record in rejected}
    assert "References section / bibliographic material" in reasons
    assert "Below paragraph triage threshold" in reasons
    assert metrics["paragraph_triage_threshold"] == 0.55
    assert metrics["sentence_anchor_threshold"] == 0.58
    assert metrics["candidate_mini_chunks_created"] == 2
    assert metrics["estimated_text_reduction_ratio"] > 0
