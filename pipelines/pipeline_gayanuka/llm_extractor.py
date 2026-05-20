# llm_extractor.py
import json
import ollama

from pipelines.pipeline_gayanuka.config import LLM_MODEL, EXTRACTION_PROMPT


def extract_citation_with_llm(first_page_text):
    prompt = f"""
Extract citation details from this paper first page.

Return ONLY valid JSON with no extra text:
{{
  "authors": "",
  "year": "",
  "title": "",
  "journal": "",
  "volume": "",
  "pages": "",
  "doi": ""
}}

Text:
{first_page_text}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )

    raw = response["message"]["content"].strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        data = json.loads(raw[start:end])

        authors = data.get("authors") or "Author not specified"
        year = data.get("year") or "Year not specified"
        title = data.get("title") or "Title not specified"
        journal = data.get("journal") or "Journal not specified"
        volume = data.get("volume") or ""
        pages = data.get("pages") or ""
        doi = data.get("doi") or ""

        citation = f"{authors} ({year}). {title}. {journal}"

        if volume:
            citation += f", {volume}"

        if pages:
            citation += f", {pages}"

        if doi:
            citation += f". DOI: {doi}"

        return citation

    except Exception:
        return "Citation not extracted"


def build_prompt(context, paper_citation):
    base_prompt = EXTRACTION_PROMPT.replace(
        "CITATION_PLACEHOLDER",
        paper_citation
    )

    return f"""
{base_prompt}

IMPORTANT OUTPUT RULES:
Return ONLY a valid JSON array.
Start with [ and end with ].
Do not use markdown.
Do not write ```json.
Do not add explanation before or after.
Do not leave any field empty.
If information is missing, write "Not specified in source".
If there is no valid knowledge, return exactly [].

Text to analyse:
{context}
"""


def parse_llm_output(raw_output):
    raw_output = raw_output.strip()
    raw_output = raw_output.replace("```json", "")
    raw_output = raw_output.replace("```", "")
    raw_output = raw_output.strip()

    start = raw_output.find("[")
    end = raw_output.rfind("]") + 1

    if start == -1 or end <= start:
        return []

    json_str = raw_output[start:end]
    return json.loads(json_str)


def fix_missing_fields(entries, paper_citation):
    fixed_entries = []

    for entry in entries:
        if "location" not in entry or not entry["location"]:
            entry["location"] = "Not specified in source"

        if "source" not in entry or not isinstance(entry["source"], dict):
            entry["source"] = {}

        if "citation" not in entry["source"] or not entry["source"]["citation"]:
            entry["source"]["citation"] = paper_citation

        if "page" not in entry["source"] or not entry["source"]["page"]:
            entry["source"]["page"] = "Not specified in source"

        fixed_entries.append(entry)

    return fixed_entries


def renumber_entry_ids(entries):
    for index, entry in enumerate(entries, start=1):
        entry["id"] = f"MK-NEW-{index}"
    return entries


def extract_entries(filtered_paragraphs, paper_citation):
    if not filtered_paragraphs:
        print("No paragraphs to extract from")
        return []

    all_entries = []
    batch_size = 5

    print(
        f"Processing {len(filtered_paragraphs)} paragraphs "
        f"in batches of {batch_size}..."
    )

    for start_index in range(0, len(filtered_paragraphs), batch_size):
        batch = filtered_paragraphs[start_index:start_index + batch_size]
        batch_number = (start_index // batch_size) + 1

        print(f"\n--- Batch {batch_number} ({len(batch)} paragraphs) ---")

        context = ""
        for para in batch:
            context += f"[Page {para['page_num']}]\n{para['text']}\n\n"

        full_prompt = build_prompt(context, paper_citation)

        print("Calling LLaMA model...")

        try:
            ollama_response = ollama.chat(
                model=LLM_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ],
                options={
                    "temperature": 0
                }
            )

            raw_output = ollama_response["message"]["content"].strip()

            print(f"RAW OUTPUT batch {batch_number}:")
            print(raw_output[:800])

            entries = parse_llm_output(raw_output)
            entries = fix_missing_fields(entries, paper_citation)

            if entries:
                print(f"Extracted {len(entries)} entries from batch {batch_number}")
                all_entries.extend(entries)
            else:
                print(f"No valid entries found in batch {batch_number}")

        except json.JSONDecodeError as e:
            print(f"JSON parse error in batch {batch_number}: {e}")
            print("Skipping this batch")

        except Exception as e:
            print(f"Error in batch {batch_number}: {e}")
            print("Skipping this batch")

    all_entries = renumber_entry_ids(all_entries)

    print(f"\nTotal extracted: {len(all_entries)} entries")
    return all_entries