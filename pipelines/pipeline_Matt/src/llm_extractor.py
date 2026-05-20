"""
LLM-backed extractor using an Ollama-style local HTTP endpoint.

Configuration via environment variables:
    OLLAMA_BASE_URL       (default: http://localhost:11434)
    OLLAMA_MODEL          (default: llama3.1:8b)
    LLM_TIMEOUT_SECONDS   (default: 90)
"""

import json
import os
import socket
import subprocess
import urllib.request
import urllib.error
from dataclasses import dataclass, field

OLLAMA_BASE_URL_DEFAULT = "http://localhost:11434"
OLLAMA_MODEL_DEFAULT = "llama3.1:8b"
LLM_TIMEOUT_SECONDS_DEFAULT = 90

# Anchor patterns that indicate non-knowledge content — checked before calling Ollama.
# Comparisons are lowercased.
_REJECT_PATTERNS = [
    "abstract:",
    "keywords:",
    "this article explores",
    "the purpose of this study",
    "this study was conducted",
    "selected randomly",
    "households were interviewed",
    "respondents",
    "questionnaire",
    "further research",
    "traditional farming system of garo tribe in netrokona district",
]

_PROMPT_TEMPLATE = """\
You are extracting structured Mandi/Garo climate, farming, environmental, and cultural knowledge from filtered evidence.

Use the ANCHOR as the only primary evidence.
Use CONTEXT only to clarify meaning, actor, location, crop, or pronouns.
Do not create facts from context-only information.
If the anchor is metadata, methodology, study purpose, title/header, recommendation, broken OCR, or not an extractable community knowledge claim, reject it.

COMPARISON HINTS ARE NOT EVIDENCE.
They may only help choose category, knowledge_type, confidence, and keywords.
Never copy facts from top_matches unless the same fact is directly stated in ANCHOR.

Return JSON only in one of these two forms:

ACCEPT:
{{
  "status": "accepted",
  "entry": {{
    "id": "AUTO-TEMP-001",
    "raw_text": "...",
    "semantic_facts": ["..."],
    "location": "...",
    "knowledge_type": "...",
    "category": "...",
    "exceptions": "",
    "confidence_level": "Low|Medium|High",
    "confidence_note": "...",
    "source": {{"citation": "...", "page": "..."}},
    "keywords": ["..."]
  }}
}}

keywords must contain exactly 4 to 6 specific items.

REJECT:
{{
  "status": "rejected",
  "reason": "...",
  "failed_checks": ["..."]
}}

ANCHOR:
{anchor_text}

CONTEXT:
{context_text}

COMPARISON HINTS:
{comparison_json}

SOURCE:
{source_json}
"""


@dataclass
class LlmExtractorConfig:
    base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL_DEFAULT)
    )
    model: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_MODEL", OLLAMA_MODEL_DEFAULT)
    )
    timeout: int = field(
        default_factory=lambda: int(
            os.environ.get("LLM_TIMEOUT_SECONDS", str(LLM_TIMEOUT_SECONDS_DEFAULT))
        )
    )


# ---------------------------------------------------------------------------
# Pre-LLM anchor quality check
# ---------------------------------------------------------------------------

def _check_anchor_quality(anchor_text: str) -> dict | None:
    """Return a rejection dict if the anchor is clearly not an extractable knowledge claim."""
    words = [w for w in anchor_text.split() if any(c.isalpha() for c in w)]
    if len(words) < 8:
        return {
            "status": "rejected",
            "reason": "Anchor text is not an extractable knowledge claim",
            "failed_checks": ["non_knowledge_anchor"],
            "anchor_text": anchor_text,
        }

    lowered = anchor_text.lower()
    for pattern in _REJECT_PATTERNS:
        if pattern in lowered:
            return {
                "status": "rejected",
                "reason": "Anchor text is not an extractable knowledge claim",
                "failed_checks": ["non_knowledge_anchor"],
                "anchor_text": anchor_text,
            }

    return None


# ---------------------------------------------------------------------------
# Post-LLM grounding and schema checks
# ---------------------------------------------------------------------------

def _validate_llm_output(entry: dict, anchor_text: str) -> list[str]:
    """Return a list of failed check names; empty means all checks pass."""
    failed: list[str] = []

    def _norm(s: str) -> str:
        return " ".join(s.split())

    raw_text = entry.get("raw_text", "")
    if not raw_text:
        failed.append("raw_text_empty")
    elif _norm(raw_text) not in _norm(anchor_text):
        failed.append("raw_text_not_grounded_in_anchor")

    semantic_facts = entry.get("semantic_facts", [])
    if not isinstance(semantic_facts, list) or len(semantic_facts) == 0:
        failed.append("semantic_facts_empty")

    keywords = entry.get("keywords", [])
    if not isinstance(keywords, list) or not (4 <= len(keywords) <= 6):
        failed.append("keywords_count_invalid")

    if entry.get("confidence_level", "") not in ("Low", "Medium", "High"):
        failed.append("confidence_level_invalid")

    if not entry.get("category", "").strip():
        failed.append("category_empty")

    if not entry.get("knowledge_type", "").strip():
        failed.append("knowledge_type_empty")

    return failed


# ---------------------------------------------------------------------------
# Ollama preflight check
# ---------------------------------------------------------------------------

def check_ollama_preflight(config: LlmExtractorConfig) -> tuple[bool, bool, str]:
    """
    Check Ollama reachability and model availability.
    Returns (reachable, model_available, error_message).
    """
    url = f"{config.base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return False, False, str(exc)

    models = body.get("models", [])
    configured_base = config.model.split(":")[0]
    model_found = any(
        config.model == m.get("name", "")
        or configured_base == m.get("name", "").split(":")[0]
        for m in models
    )
    return True, model_found, ""


# ---------------------------------------------------------------------------
# GPU stats
# ---------------------------------------------------------------------------

def _get_gpu_stats() -> dict:
    """Read first-GPU stats from nvidia-smi. Returns {"available": False} if unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return {"available": False}
        parts = [x.strip() for x in result.stdout.strip().split("\n")[0].split(",")]
        if len(parts) < 4:
            return {"available": False}
        name, util, mem_used, mem_total = parts[:4]
        return {
            "available": True,
            "name": name,
            "utilization_percent": int(util),
            "memory_used_mb": int(mem_used),
            "memory_total_mb": int(mem_total),
        }
    except Exception:
        return {"available": False}


# ---------------------------------------------------------------------------
# Core Ollama call and response parsing
# ---------------------------------------------------------------------------

def _build_prompt(candidate: dict) -> str:
    anchor_text = candidate.get("anchor_text") or candidate.get("text") or ""
    context_text = candidate.get("context_text") or ""
    comparison = candidate.get("comparison", {})
    source_doc = candidate.get("source_document", "")
    page = candidate.get("page", "page not available")

    comparison_json = json.dumps(
        {
            "suggested_category": comparison.get("suggested_category", ""),
            "suggested_knowledge_type": comparison.get("suggested_knowledge_type", ""),
            "confidence_hint": comparison.get("confidence_hint", ""),
            "top_matches": comparison.get("top_matches", [])[:3],
        },
        indent=2,
    )

    source_json = json.dumps(
        {"source_document": source_doc, "page": page},
        indent=2,
    )

    return _PROMPT_TEMPLATE.format(
        anchor_text=anchor_text,
        context_text=context_text,
        comparison_json=comparison_json,
        source_json=source_json,
    )


def _call_ollama(prompt: str, config: LlmExtractorConfig) -> tuple[str, int, int]:
    """Call Ollama /api/generate. Returns (response_text, prompt_chars, response_chars)."""
    url = f"{config.base_url.rstrip('/')}/api/generate"
    payload = json.dumps(
        {
            "model": config.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=config.timeout) as resp:
        body = resp.read().decode("utf-8")

    ollama_resp = json.loads(body)
    response_text = ollama_resp.get("response", "")
    return response_text, len(prompt), len(response_text)


def _parse_llm_response(text: str) -> dict:
    """Parse LLM JSON response, tolerating markdown code fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        end = -1 if lines[-1].strip().startswith("```") else len(lines)
        stripped = "\n".join(lines[1:end]).strip()

    parsed = json.loads(stripped)
    status = parsed.get("status")
    if status not in ("accepted", "rejected"):
        raise ValueError(f"Unexpected LLM response status: {status!r}")
    return parsed


def _assign_entry_id(entry: dict, entry_number: int) -> dict:
    result = dict(entry)
    result["id"] = f"MK-CL-{entry_number:03d}"
    return result


# ---------------------------------------------------------------------------
# Public extraction function
# ---------------------------------------------------------------------------

def extract_entry_llm(
    candidate: dict,
    source_document: str,
    entry_number: int,
    config: LlmExtractorConfig | None = None,
) -> tuple[dict | None, dict | None, int, int, bool]:
    """
    Extract one entry via LLM.

    Returns (entry, rejection, prompt_chars, response_chars, llm_failed).
    Exactly one of entry/rejection is non-None on non-failure paths.
    Pre-check rejections return llm_failed=False and prompt_chars=0 (no Ollama call).
    Hard failures (connection error, timeout, parse error) return llm_failed=True.
    """
    if config is None:
        config = LlmExtractorConfig()

    anchor_text = candidate.get("anchor_text") or candidate.get("text") or ""

    # Pre-LLM quality check — no Ollama call if anchor is clearly not extractable
    precheck = _check_anchor_quality(anchor_text)
    if precheck is not None:
        return None, precheck, 0, 0, False

    prompt = _build_prompt(candidate)

    try:
        response_text, prompt_chars, response_chars = _call_ollama(prompt, config)
        parsed = _parse_llm_response(response_text)
    except Exception as exc:
        is_timeout = (
            isinstance(exc, (TimeoutError, socket.timeout))
            or isinstance(getattr(exc, "reason", None), socket.timeout)
            or "timed out" in str(exc).lower()
        )
        rejection = {
            "status": "rejected",
            "reason": "LLM request timed out" if is_timeout else "LLM extraction failed",
            "failed_checks": ["llm_timeout"] if is_timeout else ["llm_extraction_failed"],
            "llm_error": str(exc),
        }
        return None, rejection, len(prompt), 0, True

    if parsed["status"] == "rejected":
        return None, parsed, prompt_chars, response_chars, False

    # Post-LLM grounding and schema checks
    entry = parsed.get("entry", {})
    failed_checks = _validate_llm_output(entry, anchor_text)
    if failed_checks:
        return (
            None,
            {
                "status": "rejected",
                "reason": "LLM accepted output failed grounding/schema checks",
                "failed_checks": ["llm_postcheck_failed"] + failed_checks,
            },
            prompt_chars,
            response_chars,
            False,
        )

    entry = _assign_entry_id(entry, entry_number)
    # Always overwrite source with authoritative candidate metadata
    entry["source"] = {
        "citation": candidate.get("source_document") or source_document,
        "page": candidate.get("page", "page not available"),
    }

    return entry, None, prompt_chars, response_chars, False
