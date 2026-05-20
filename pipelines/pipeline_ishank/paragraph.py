import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from extract_entries import extract_from_paragraphs


def main():

    # ── CONFIG ────────────────────────────────────────
    SOURCE_CITATION = "Uddin MS, Ahmed R, Khan MFK, Khan MASA, Rahman MS (2017), Traditional farming system of Garo tribe in Netrokona district of Bangladesh. Journal of Agroforestry and Environment, 1(1): 43-53"
    SOURCE_LOCATION = "Durgapur, Netrokona, Bangladesh"

    # ── PARAGRAPHS ────────────────────────────────────
    # Paste paragraphs you have manually identified as
    # containing climate knowledge. One string per paragraph.
    PARAGRAPHS = [
        "They always make their house south facing in order to ensure maximum sunlight and wind. They also do it in order to keep their rooms free from water from the Kal baishaki storm, which always comes from North West direction.",
        "Timber species are planted usually away from their home especially in the northwest side of home to protect their living houses.",
        "The plain land is generally used for rain fed crop e.g. Aman and Aus rice. But flood free area is suitable for high yielding rice cultivation in monsoon.",
        "The place where light and air is available and free from floodwater is suitable for nursery bed.",
        "It was reported that they harvested the tree species during the winter season. Sattar (1998) assessed the scientific basis of the reason that trees has lesser chance of attack by the fungus and insects during winter season due to low temperature and humidity.",
        "Slopes around the tilla land are protected by raising hedges which also reduce the velocity of the water reaching the plain land.",
    ]
    # ─────────────────────────────────────────────────

    import requests
    try:
        requests.get("http://localhost:11434", timeout=5)
        print("Ollama is running")
    except:
        print("ERROR: Ollama is not running.")
        return

    print("=" * 50)
    print("CLIMATE KNOWLEDGE EXTRACTION PIPELINE")
    print("Mode: PARAGRAPH")
    print("=" * 50)
    print(f"Source:     {SOURCE_CITATION[:60]}...")
    print(f"Location:   {SOURCE_LOCATION}")
    print(f"Paragraphs: {len(PARAGRAPHS)}")
    print("=" * 50)

    print("\nExtracting climate knowledge...")
    print("This may take a few minutes...\n")

    new_entries = extract_from_paragraphs(
        paragraphs=PARAGRAPHS,
        source_citation=SOURCE_CITATION,
        source_location=SOURCE_LOCATION
    )

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    if new_entries:
        print(f"Total new entries extracted: {len(new_entries)}\n")
        for entry in new_entries:
            conf = entry['confidence_level']
            print(f"  {entry['id']} | {conf:6} | {entry['category']:22} | {entry['semantic_fact'][:60]}...")
    else:
        print("  No new entries extracted.")


if __name__ == "__main__":
    main()