# config.py

# Model to use
LLM_MODEL = "llama3"

# Your existing dataset
EXISTING_DATASET = "fixed_short.json"

# Output folder
OUTPUT_FOLDER = "output"

# Minimum score to pass paragraph filter (out of 5)
MIN_SCORE = 4

# Keywords that must appear for a paragraph to be considered
MANDI_KEYWORDS = [
    "garo", "mandi", "gilachara", "haluaghat",
    "madhupur", "gazirbhita", "mymensingh"
]

CLIMATE_KEYWORDS = [
    "climate", "rain", "flood", "drought", "temperature",
    "season", "weather", "monsoon", "storm", "water",
    "crop", "farm", "harvest", "plant", "fish", "forest",
    "soil", "land", "cultivat", "grow"
]

# Sections to skip
SKIP_SECTIONS = [
    "abstract", "introduction", "methodology", "method",
    "literature review", "references", "bibliography",
    "acknowledgement", "conclusion", "study area",
    "data collection", "sampling", "data analysis"
]

# JSON output format instruction for LLM
EXTRACTION_PROMPT = """
You are extracting traditional climate and environmental knowledge entries 
from a research paper about the Mandi or Garo indigenous community in Bangladesh.

STRICT RULES — only extract if ALL of these are true:
1. The passage is specifically about Mandi or Garo community in Bangladesh
2. It relates to climate, environment, seasons, crops, plants or water
3. It describes something the community actually observes or does
4. It is directly stated in the text — do not infer or add anything
5. It is specific enough to be meaningful on its own

OUTPUT FORMAT — return ONLY a valid JSON array like this:
[
  {
    "id": "MK-NEW-1",
    "raw_text": "exact short quote from the text",
    "semantic_fact": "plain factual statement — no interpretation",
    "location": "location": "specific village/district if stated, otherwise write 'Not specified in source'",/
    "knowledge_type": "Agricultural adaptation strategies OR Traditional environmental observations OR Local indicators of climate variability OR Seasonal forecasting practices",
    "category": "Farming Adaptation OR Drought Response OR Flood Response OR Crop Timing OR Plant Use OR Seasonal Observation OR Rain Prediction",
    "exceptions": "No exceptions documented in source.",
    "confidence_level": "High OR Medium OR Low",
    "confidence_note": "brief honest reason based only on what is in the text",
    "source": {
      "citation": "CITATION_PLACEHOLDER",
      "page": "page number or section"
    },
    "keywords": ["garo", "mandi", "other relevant keywords"]
  }
]

If NO valid entries exist return an empty array: []
Return ONLY the JSON array. No explanation. No extra text.
"""