> Current implementation notes generated after Iteration 6 was completed.

# Iteration 6 — Embedding-Based Relevance Screening

## Purpose

This iteration introduces a preliminary semantic relevance filter for the knowledge preservation pipeline.

Incoming chunks from the extraction pipeline are embedded and compared against the accepted combined dataset. Chunks with high semantic similarity are flagged as likely relevant and passed forward for structured extraction. Lower-scoring chunks are flagged for manual review rather than automatically deleted, because they may contain new knowledge not yet represented in the dataset.

This is not a chatbot. It is an early retrieval and relevance validation step that supports the future RAG-based knowledge preservation system.

---

## How It Works

```
Combined structured dataset (data/combined_fixed_dataset.json)
  ↓
Build embedding records from each dataset entry (raw_text field)
  ↓
Embed all records -> Build FAISS index (data/indexes/combined_fixed_dataset.faiss)
  ↓
Incoming chunks from extraction pipeline (data/sample_incoming_chunks.json)
  ↓
Embed each chunk as a query
  ↓
Search FAISS index for top-k most similar dataset records
  ↓
Assign relevance label based on best similarity score
  ↓
Write results to output/relevance_screening_results.json
Write summary to output/relevance_screening_summary.json
```

---

## Why This Matters

The existing rule-based prefilter (`src/prefilter.py`) uses keyword matching. It can miss relevant chunks when the wording differs — for example:

| Keyword the filter looks for | How the source may say it |
|------------------------------|--------------------------|
| flood control | water flow management |
| seasonal practice | crop timing decision |
| seed preservation | seed storage technique |
| foraging | forest collection |

Embedding-based screening compares **meaning** rather than exact words, so it catches semantically similar content even when vocabulary differs.

---

## Similarity Method

Embeddings are produced by `sentence-transformers/all-MiniLM-L6-v2` with L2 normalisation. The FAISS index uses `IndexFlatIP` (inner product). With L2-normalised vectors, inner product equals cosine similarity. Scores range from -1 to 1; higher means more similar.

---

## Relevance Thresholds

| Score | Label | Suggested action |
|-------|-------|-----------------|
| ≥ 0.70 | High relevance | send_to_extraction |
| 0.55 – 0.69 | Possible relevance | manual_review |
| < 0.55 | Low relevance | manual_review_or_reject |

**Important:** Low-scoring chunks are never automatically deleted. They are flagged for manual review because they may contain genuinely new knowledge not yet represented in the combined dataset. This method can only detect similarity to what already exists; it cannot discover novel knowledge on its own.

---

## Files Added

| File | Purpose |
|------|---------|
| `scripts/screen_chunks_by_embedding.py` | Main screening script |
| `data/combined_fixed_dataset.json` | Combined accepted knowledge records (built from output/*/accepted_entries.json) |
| `data/sample_incoming_chunks.json` | 10 test chunks for demonstration |
| `data/indexes/combined_fixed_dataset.faiss` | FAISS index built from dataset embeddings (generated on first run) |
| `data/indexes/combined_fixed_dataset_records.json` | Flat embedding records with metadata (generated on first run) |
| `output/relevance_screening_results.json` | Per-chunk results with top matches and relevance labels |
| `output/relevance_screening_summary.json` | Aggregate counts and settings |

---

## Command

```bash
python scripts/screen_chunks_by_embedding.py \
  --chunks data/sample_incoming_chunks.json \
  --dataset data/combined_fixed_dataset.json \
  --index data/indexes/combined_fixed_dataset.faiss \
  --records data/indexes/combined_fixed_dataset_records.json \
  --top-k 5 \
  --out output/relevance_screening_results.json \
  --summary output/relevance_screening_summary.json
```

On the first run the script embeds all dataset records and saves the FAISS index. Subsequent runs reload the saved index instead of re-embedding.

---

## Input Format

**Preferred (dict format with metadata):**
```json
[
  {
    "chunk_id": "chunk_001",
    "source_file": "example.pdf",
    "page": "4",
    "text": "Incoming paragraph text here..."
  }
]
```

**Also supported (plain strings):**
```json
[
  "Incoming paragraph text here...",
  "Another paragraph text here..."
]
```

---

## Output Format

### Results file (`relevance_screening_results.json`)

```json
[
  {
    "chunk_id": "chunk_001",
    "source_file": "new_field_study.pdf",
    "page": "3",
    "chunk_text": "Garo women dry seeds on bamboo mats...",
    "top_matches": [
      {
        "rank": 1,
        "embedding_id": "MK-CLEAN-006",
        "parent_id": "MK-CLEAN-006",
        "score": 0.83,
        "category": "Seasonal Observation",
        "knowledge_type": "Traditional environmental observations",
        "matched_fact": "Garo women traditionally select which seed varieties...",
        "source": {
          "citation": "sample_clean_input.txt",
          "page": "page not available"
        }
      }
    ],
    "best_score": 0.83,
    "probable_relevance": "high",
    "suggested_action": "send_to_extraction"
  }
]
```

### Summary file (`relevance_screening_summary.json`)

```json
{
  "total_chunks": 10,
  "high_relevance": 6,
  "possible_relevance": 2,
  "low_relevance": 2,
  "model": "sentence-transformers/all-MiniLM-L6-v2",
  "top_k": 5,
  "thresholds": {
    "high": 0.70,
    "possible": 0.55
  }
}
```

---

## Limitations

- Thresholds (0.70 / 0.55) are preliminary and should be tuned after testing with real source documents.
- The screening can only detect similarity to knowledge already in the combined dataset. Genuinely novel knowledge will score low even if it is valuable.
- The combined dataset currently contains mock/sample entries. Accuracy will improve as real accepted records are added.

---

## Dependencies Added

```
sentence-transformers>=2.2
faiss-cpu>=1.7
```
