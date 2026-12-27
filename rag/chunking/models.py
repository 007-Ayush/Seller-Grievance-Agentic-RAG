"""Plain data containers for the chunking layer (dataclasses, like the parsing layer).

`to_dict` / `from_dict` give the stable JSON round-trip the chunk cache relies on.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Self

from rag.parsing.models import ParsedDocument

CHUNK_KINDS = ("clause", "faq", "table_row", "text")


@dataclass(frozen=True)
class DocMeta:
    """Corpus metadata copied onto every chunk of a document."""

    doc_id: str
    title: str
    doc_type: str
    scope: str
    source_url: str | None = None
    version: str = ""
    last_updated: str | None = None
    effective_date: str | None = None

    @classmethod
    def from_parsed(cls, doc: ParsedDocument) -> Self:
        """Metadata as the parser saw it (no manifest: `source_url` is only known from the doc)."""
        return cls(
            doc_id=doc.doc_id,
            title=doc.title,
            doc_type=doc.doc_type,
            scope=doc.scope,
            source_url=doc.source_url,
            version=doc.version,
            last_updated=doc.last_updated,
            effective_date=doc.effective_date,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    """One retrievable unit. `text` is raw; `embed_text` is what gets embedded.

    `part` / `parts` say which piece of a split clause this is (1 of 1 when not split).
    `flags` carries anomaly markers raised while chunking (see `rag.chunking.anomalies`).
    """

    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: str
    scope: str
    source_url: str | None
    version: str
    last_updated: str | None
    effective_date: str | None
    section_path: list[str]
    clause_ref: str | None
    parent_id: str
    page_start: int
    page_end: int
    kind: str
    text: str
    embed_text: str
    token_count: int
    content_hash: str
    boilerplate: bool = False
    weight: float = 1.0
    dedup_group: str | None = None
    part: int = 1
    parts: int = 1
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class ParentSection:
    """A whole section's text (capped), for expanding a retrieved chunk to its context."""

    parent_id: str
    doc_id: str
    section_path: list[str]
    text: str
    token_count: int
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ChunkedDocument:
    """All chunks of one document, plus the parent sections they point at."""

    doc_id: str
    chunks: list[Chunk] = field(default_factory=list)
    parents: dict[str, ParentSection] = field(default_factory=dict)
    parse_hash: str = ""
