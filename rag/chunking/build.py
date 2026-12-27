"""`chunk_document`: one parsed document + its corpus metadata -> chunks and parent sections."""

import hashlib
import json
from collections.abc import Mapping

from rag.chunking.boilerplate import unit_group
from rag.chunking.config import ChunkConfig
from rag.chunking.models import Chunk, ChunkedDocument, DocMeta
from rag.chunking.parents import build_parents, parent_id_for
from rag.chunking.text import (
    approx_tokens,
    content_hash,
    count_words,
    split_text,
    tokens_for_words,
)
from rag.chunking.units import Unit, build_units, merge_tiny
from rag.parsing.models import ParsedDocument

MIN_BODY_SHARE = 2  # a FAQ answer keeps at least 1/2 of the size budget, however long the question


def parse_hash(parsed: ParsedDocument) -> str:
    """sha256 (hex) of the parsed document's canonical JSON: changes whenever the parse does."""
    payload = json.dumps(parsed.to_dict(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embed_text(title: str, section_path: list[str], text: str) -> str:
    """What gets embedded: the breadcrumb plus the text, so a chunk stands alone."""
    return f"{title} > {' > '.join(section_path)}\n{text}"


def _pieces(unit: Unit, config: ChunkConfig) -> list[str]:
    """The chunk texts of a unit: whole, or split at sentence boundaries with overlap."""
    if unit.kind == "table_row" or not unit.text:
        return [unit.full_text]
    lead_tokens = tokens_for_words(count_words(unit.lead))
    budget = max(config.max_tokens - lead_tokens, config.max_tokens // MIN_BODY_SHARE)
    overlap = min(config.overlap_tokens, budget // 2)
    return [unit.lead + piece for piece in split_text(unit.text, budget, overlap)]


def _chunk(
    unit: Unit,
    text: str,
    meta: DocMeta,
    config: ChunkConfig,
    ordinal: int,
    part: tuple[int, int],
) -> Chunk:
    digest = content_hash(text)
    boilerplate = unit.group is not None
    return Chunk(
        chunk_id=f"{meta.doc_id}:{ordinal:04d}:{digest[:8]}",
        doc_id=meta.doc_id,
        doc_title=meta.title,
        doc_type=meta.doc_type,
        scope=meta.scope,
        source_url=meta.source_url,
        version=meta.version,
        last_updated=meta.last_updated,
        effective_date=meta.effective_date,
        section_path=list(unit.section_path),
        clause_ref=unit.clause_ref,
        parent_id=parent_id_for(meta.doc_id, unit.section_path),
        page_start=unit.page_start,
        page_end=unit.page_end,
        kind=unit.kind,
        text=text,
        embed_text=embed_text(meta.title, unit.section_path, text),
        token_count=approx_tokens(text),
        content_hash=digest,
        boilerplate=boilerplate,
        weight=config.boilerplate_weight if boilerplate else 1.0,
        dedup_group=unit.group,
        part=part[0],
        parts=part[1],
        flags=list(unit.flags),
    )


def chunk_document(
    parsed: ParsedDocument,
    meta: DocMeta,
    config: ChunkConfig | None = None,
    boilerplate: Mapping[int, str] | None = None,
) -> ChunkedDocument:
    """Chunk one document.

    `boilerplate` maps block index -> dedup group id for blocks that recur across documents
    (see `rag.chunking.boilerplate.find_boilerplate`); without it nothing is flagged, because
    boilerplate is a property of the whole corpus and not of one document.
    """
    config = config or ChunkConfig()
    units = build_units(parsed.blocks, config.preamble_label)
    for unit in units:
        unit.group = unit_group(unit, parsed.blocks, boilerplate or {})
    parents = build_parents(meta.doc_id, units, config.parent_max_tokens)
    chunks: list[Chunk] = []
    for unit in merge_tiny(units, config.min_tokens, config.max_tokens):
        texts = _pieces(unit, config)
        for number, text in enumerate(texts, start=1):
            chunks.append(_chunk(unit, text, meta, config, len(chunks), (number, len(texts))))
    return ChunkedDocument(meta.doc_id, chunks, parents, parse_hash(parsed))
