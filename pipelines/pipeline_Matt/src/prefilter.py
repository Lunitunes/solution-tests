"""Cheap structural pre-filter for obvious non-content chunks.

This filter is intentionally not a relevance judge. It only removes document
sections that are very unlikely to contain extractable knowledge, such as
references, bibliography, acknowledgements, author metadata, and empty text.
Semantic relevance should be handled by later screening stages.
"""

from __future__ import annotations

import re
from typing import MutableMapping

SectionState = MutableMapping[str, str | None]

_ACTIVE_SECTION_KEY = "active_noise_section"

_REFERENCE_HEADING_RE = re.compile(r"^\s*references\b", re.IGNORECASE)
_BIBLIOGRAPHY_HEADING_RE = re.compile(
    r"^\s*(bibliography|works cited|literature cited)\b",
    re.IGNORECASE,
)
_ACKNOWLEDGEMENTS_HEADING_RE = re.compile(
    r"^\s*acknowledg(e)?ments?\b",
    re.IGNORECASE,
)
_AUTHOR_METADATA_RE = re.compile(
    r"\b(university|institute|faculty|corresponding\s+author|"
    r"email|e-mail)\b",
    re.IGNORECASE,
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _set_active_section(section_state: SectionState | None, section: str | None) -> None:
    if section_state is not None:
        section_state[_ACTIVE_SECTION_KEY] = section


def _active_section(section_state: SectionState | None) -> str | None:
    if section_state is None:
        return None
    return section_state.get(_ACTIVE_SECTION_KEY)


def _looks_like_author_metadata(text: str) -> bool:
    """Detect chunks that are mostly title/author/affiliation metadata."""
    lowered = text.lower()
    if "abstract" in lowered:
        return False
    if len(text) > 600:
        return False
    return bool(_AUTHOR_METADATA_RE.search(text))


def passes_prefilter(
    chunk_text: str,
    section_state: SectionState | None = None,
) -> tuple[bool, list[str]]:
    """Return (passes, failed_checks). failed_checks is empty when passes=True."""
    text = _normalise(chunk_text)

    if not text or not re.search(r"[A-Za-z0-9]", text):
        return False, ["empty_or_unreadable_text"]

    if _REFERENCE_HEADING_RE.search(text):
        _set_active_section(section_state, "references_section")
        return False, ["references_section"]

    if _BIBLIOGRAPHY_HEADING_RE.search(text):
        _set_active_section(section_state, "bibliography_section")
        return False, ["bibliography_section"]

    if _ACKNOWLEDGEMENTS_HEADING_RE.search(text):
        _set_active_section(section_state, "acknowledgements_section")
        return False, ["acknowledgements_section"]

    active_section = _active_section(section_state)
    if active_section in {"references_section", "bibliography_section"}:
        return False, [active_section]

    if active_section == "acknowledgements_section":
        return False, [active_section]

    if _looks_like_author_metadata(text):
        return False, ["author_affiliation_or_metadata"]

    return True, []
