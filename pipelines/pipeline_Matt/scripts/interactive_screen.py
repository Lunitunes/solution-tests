"""
Interactive runner for the embedding-based relevance screening pipeline.
Prompts for each stage and setting, then runs the pipeline.
"""

import os
import sys

import screen_chunks_by_embedding as pipeline


def ask(prompt, default):
    """Prompt with a default shown in brackets. Return default if user presses Enter."""
    response = input(f"  {prompt} [{default}]: ").strip()
    return response if response else default


def ask_yes_no(prompt, default_yes=True):
    hint = "Y/n" if default_yes else "y/N"
    response = input(f"  {prompt} [{hint}]: ").strip().lower()
    if not response:
        return default_yes
    return response in ("y", "yes")


def check_file(path, label):
    if not os.path.exists(path):
        print(f"  Warning: {label} not found at: {path}")
        if not ask_yes_no("Continue anyway?", default_yes=False):
            sys.exit("Aborted.")


def main():
    print("\n=== Embedding-Based Relevance Screening ===\n")

    # --- Stage 1: Input chunks ---
    print("--- Stage 1: Input chunks ---")
    chunks_path = ask("Chunks file", "data/sample_incoming_chunks.json")
    check_file(chunks_path, "Chunks file")

    # --- Stage 2: Dataset ---
    print("\n--- Stage 2: Dataset ---")
    dataset_path = ask("Dataset file", "data/combined_fixed_dataset.json")
    check_file(dataset_path, "Dataset file")

    # --- Stage 3: FAISS Index ---
    print("\n--- Stage 3: FAISS Index ---")
    default_index = "data/indexes/combined_fixed_dataset.faiss"
    default_records = "data/indexes/combined_fixed_dataset_records.json"

    index_exists = os.path.exists(default_index) and os.path.exists(default_records)
    if index_exists:
        print(f"  Existing index found: {default_index}")
        rebuild = ask_yes_no("Rebuild index from scratch?", default_yes=False)
        if rebuild:
            os.remove(default_index)
            if os.path.exists(default_records):
                os.remove(default_records)
            print("  Existing index removed - will rebuild on run.")

    index_path = ask("Index file", default_index)
    records_path = ask("Embedding records file", default_records)

    # --- Stage 4: Screening settings ---
    print("\n--- Stage 4: Screening settings ---")
    top_k = int(ask("Top-K matches per chunk", "5"))

    print(f"  Current thresholds: high >= {pipeline.THRESHOLDS['high']}, possible >= {pipeline.THRESHOLDS['possible']}")
    change_thresholds = ask_yes_no("Change thresholds?", default_yes=False)
    if change_thresholds:
        high_thresh = float(ask("High relevance threshold", str(pipeline.THRESHOLDS["high"])))
        possible_thresh = float(ask("Possible relevance threshold", str(pipeline.THRESHOLDS["possible"])))
        pipeline.THRESHOLDS["high"] = high_thresh
        pipeline.THRESHOLDS["possible"] = possible_thresh

    # --- Stage 5: Output ---
    print("\n--- Stage 5: Output ---")
    out_path = ask("Results file", "output/relevance_screening_results.json")
    summary_path = ask("Summary file", "output/relevance_screening_summary.json")

    # --- Confirmation ---
    print("\n--- Ready to run ---")
    print(f"  Chunks:            {chunks_path}")
    print(f"  Dataset:           {dataset_path}")
    print(f"  Index:             {index_path}")
    print(f"  Embedding records: {records_path}")
    print(f"  Top-K:             {top_k}")
    print(f"  Thresholds:        high >= {pipeline.THRESHOLDS['high']}, possible >= {pipeline.THRESHOLDS['possible']}")
    print(f"  Results:           {out_path}")
    print(f"  Summary:           {summary_path}")
    print()

    if not ask_yes_no("Run?", default_yes=True):
        sys.exit("Aborted.")

    print()

    # --- Run the pipeline ---
    try:
        import faiss  # noqa: F401
    except ImportError:
        sys.exit("Error: faiss-cpu is not installed.\nRun: pip install faiss-cpu")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("Error: sentence-transformers is not installed.\nRun: pip install sentence-transformers")

    print(f"Loading embedding model: {pipeline.MODEL_NAME}")
    model = SentenceTransformer(pipeline.MODEL_NAME)

    print(f"\nLoading dataset: {dataset_path}")
    dataset = pipeline.load_dataset(dataset_path)
    records = pipeline.build_embedding_records(dataset)
    print(f"  {len(records)} embedding records from {len(dataset)} dataset entries.")

    print(f"\nPreparing FAISS index...")
    index, records = pipeline.get_or_build_index(records, model, index_path, records_path)

    print(f"\nLoading chunks: {chunks_path}")
    chunks = pipeline.load_chunks(chunks_path)
    print(f"  {len(chunks)} chunks loaded.")

    print(f"\nScreening chunks (top_k={top_k})...")
    results = pipeline.screen_chunks(chunks, model, index, records, top_k)

    print(f"\nWriting output files...")
    pipeline.write_json(results, out_path, "Results")
    summary = pipeline.build_summary(results, top_k)
    pipeline.write_json(summary, summary_path, "Summary")

    print(f"\n--- Screening complete ---")
    print(f"  Total chunks : {summary['total_chunks']}")
    print(f"  High         : {summary['high_relevance']}")
    print(f"  Possible     : {summary['possible_relevance']}")
    print(f"  Low          : {summary['low_relevance']}")
    print()


if __name__ == "__main__":
    main()
