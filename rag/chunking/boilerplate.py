"""Boilerplate: paragraphs repeated word for word across documents (kept, flagged, down-weighted).

Candidates come from `rag.corpus.dedup.find_duplicates` (same normalisation as the corpus audit):
blocks it finds in at least `min_documents - 1` other documents. Of those, only EXACT duplicates
count: blocks with the same normalised text, present in at least `min_documents` distinct
documents, share a content-derived `dedup_group` id and are flagged. Near-copies (a template
paragraph where only a category name changes) are real, document-specific content: they stay
unflagged here and remain informational in the `rag.corpus` dedup report.
"""

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence

from rag.chunking.units import Unit
from rag.corpus.dedup import MIN_WORDS, find_duplicates, tokens
from rag.parsing.models import Block, ParsedDocument

BoilerplateMap = dict[str, dict[int, str]]  # doc_id -> {block index -> dedup group id}
_GROUPABLE_KINDS = ("text", "clause")


def _group_id(normalised: str) -> str:
    """Id from the content alone, not from document names."""
    return f"dup-{hashlib.sha256(normalised.encode('utf-8')).hexdigest()[:10]}"


def find_boilerplate(docs: Sequence[ParsedDocument], min_documents: int = 3) -> BoilerplateMap:
    """Blocks whose exact (normalised) text occurs in `min_documents`+ documents, with group id."""
    by_id = {doc.doc_id: doc for doc in docs}
    findings = find_duplicates(list(docs)).findings
    candidates = [
        (f.doc_id, f.block_index) for f in findings if len(f.matches) + 1 >= min_documents
    ]
    exact: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for doc_id, block_index in candidates:
        normalised = " ".join(tokens(by_id[doc_id].blocks[block_index].text))
        exact[normalised].append((doc_id, block_index))
    found: BoilerplateMap = {}
    for normalised, members in exact.items():
        if len({doc_id for doc_id, _ in members}) < min_documents:
            continue
        group = _group_id(normalised)
        for doc_id, block_index in members:
            found.setdefault(doc_id, {})[block_index] = group
    return found


def unit_group(unit: Unit, blocks: Sequence[Block], flagged: Mapping[int, str]) -> str | None:
    """The dedup group of a text/clause unit, or None if it is not (entirely) boilerplate.

    A unit is boilerplate when every block in it that is long enough to be judged is flagged,
    and all of those flags point at the same group.
    """
    if unit.kind not in _GROUPABLE_KINDS or not flagged:
        return None
    groups = {flagged[i] for i in unit.blocks if i in flagged}
    unjudged_long = any(
        i not in flagged and len(tokens(blocks[i].text)) >= MIN_WORDS for i in unit.blocks
    )
    return next(iter(groups)) if len(groups) == 1 and not unjudged_long else None
