"""Tiny in-memory documents for the chunking tests (synthetic text, nothing from the corpus)."""

from typing import Any

from rag.chunking import ChunkConfig, ChunkedDocument, DocMeta, chunk_document
from rag.parsing.models import Block, ParsedDocument
from tests.parsing.factories import good_doc


def heading(text: str, level: int = 2, ref: str | None = None) -> Block:
    meta: dict[str, Any] = {"level": level}
    if ref:
        meta["clause_ref"] = ref
    return Block("heading", text, [text], 1, 1, meta)


def para(text: str, path: str = "1. Scope", kind: str = "paragraph", **meta: Any) -> Block:
    return Block(kind, text, [path], 1, 1, dict(meta))


def clause(text: str, ref: str, path: str, level: int = 1) -> Block:
    meta = {"level": level, "marker": "number", "clause_ref": ref}
    return Block("list_item", text, [path], 1, 1, meta)


def sentences(count: int, start: int = 0) -> str:
    """`count` distinct sentences of 22 words each (so 12 of them are 264 words)."""
    return " ".join(
        f"Rule number {i} says that every seller must keep the listing record, answer the "
        f"buyer, and file the report within {i} days."
        for i in range(start, start + count)
    )


def paragraph_of(words: int, label: str = "Filler") -> str:
    """Exactly `words` words, starting with a label so that paragraphs differ."""
    return " ".join([label, *["alpha"] * (words - 1)])


def make_doc(blocks: list[Block], doc_id: str = "doc-a", **overrides: Any) -> ParsedDocument:
    fields = {"title": "Doc A", "doc_family": doc_id, **overrides}
    return good_doc(doc_id=doc_id, blocks=blocks, **fields)


def chunk(
    doc: ParsedDocument,
    config: ChunkConfig | None = None,
    boilerplate: dict[int, str] | None = None,
) -> ChunkedDocument:
    return chunk_document(doc, DocMeta.from_parsed(doc), config or ChunkConfig(), boilerplate)
