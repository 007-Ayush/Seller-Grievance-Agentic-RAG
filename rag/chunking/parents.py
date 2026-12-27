"""Parent sections: a section's full text (capped) that a retrieved chunk can expand to."""

import hashlib
from collections.abc import Iterable

from rag.chunking.models import ParentSection
from rag.chunking.text import approx_tokens, count_words, words_for_tokens
from rag.chunking.units import Unit


def parent_id_for(doc_id: str, section_path: list[str]) -> str:
    """Stable id of a section: the document plus a hash of its heading path."""
    digest = hashlib.sha256(" > ".join(section_path).encode("utf-8")).hexdigest()
    return f"{doc_id}:s:{digest[:8]}"


def _cap(paragraphs: Iterable[str], max_tokens: int) -> tuple[str, bool]:
    """Join paragraphs until the next one would pass the cap (cut at a paragraph boundary).

    The first paragraph is always kept; if it alone is over the cap it is cut at a word.
    """
    limit = words_for_tokens(max_tokens)
    kept: list[str] = []
    used = 0
    for paragraph in paragraphs:
        words = count_words(paragraph)
        if kept and used + words > limit:
            return "\n\n".join(kept), True
        if not kept and words > limit:
            return " ".join(paragraph.split()[:limit]), True
        kept.append(paragraph)
        used += words
    return "\n\n".join(kept), False


def build_parents(doc_id: str, units: list[Unit], max_tokens: int) -> dict[str, ParentSection]:
    """One `ParentSection` per distinct section path among `units` (in first-seen order)."""
    sections: dict[tuple[str, ...], list[Unit]] = {}
    for unit in units:
        sections.setdefault(tuple(unit.section_path), []).append(unit)
    parents: dict[str, ParentSection] = {}
    for path, members in sections.items():
        text, truncated = _cap((u.full_text for u in members), max_tokens)
        section_path = list(path)
        parent_id = parent_id_for(doc_id, section_path)
        parents[parent_id] = ParentSection(
            parent_id, doc_id, section_path, text, approx_tokens(text), truncated
        )
    return parents
