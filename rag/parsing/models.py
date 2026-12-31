"""Plain data containers for the parsing layer.

Why dataclasses and not pydantic: the parsing layer must import only stdlib + pymupdf
(the chunker downstream decides how to validate). `to_dict`/`from_dict` give a stable JSON
round-trip so parsed documents can be cached on disk and re-chunked without re-reading PDFs.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Self

from rag.constants import DOC_SCOPES, REAL

# Bump SCHEMA_VERSION when the shape of `ParsedDocument` / `Block` changes, and PARSER_VERSION
# when parser behaviour changes (new cleaning rule, new meta key, ...). Either bump makes the
# parse cache treat every existing output as stale, so `python -m rag.parsing` re-parses.
SCHEMA_VERSION = 1
PARSER_VERSION = "1.0.0"

BLOCK_KINDS = (
    "heading",
    "paragraph",
    "list_item",
    "callout",
    "table_row",
    "faq_question",
    "faq_answer",
)

DOC_TYPES = ("guide", "policy", "fee_schedule", "terms", "agreement")


@dataclass
class Block:
    """One structural unit of a document (a heading, a clause, a table row, ...).

    `section_path` is the chain of headings above the block (e.g. ["Policy basics",
    "Allowed"]); the chunker uses it as the chunk's breadcrumb. `meta` carries kind-specific
    details (heading level, table id/column/row cells, FAQ id, `clause_ref`, ...).
    """

    kind: str
    text: str
    section_path: list[str]
    page_start: int
    page_end: int
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in BLOCK_KINDS:
            raise ValueError(f"unknown block kind {self.kind!r}")

    @property
    def path(self) -> str:
        """Human readable breadcrumb, e.g. 'Policy basics > Allowed'."""
        return " > ".join(self.section_path)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        return cls(
            kind=data["kind"],
            text=data["text"],
            section_path=list(data["section_path"]),
            page_start=data["page_start"],
            page_end=data["page_end"],
            meta=dict(data.get("meta", {})),
        )


@dataclass
class ParsedDocument:
    """A cleaned, structured document ready for clause/table-level chunking.

    Identity and versioning: `doc_family` names a document across all of its versions
    (e.g. 'prohibited-alcohol'); `doc_id` names one version; `version` and `effective_date`
    order the versions; `supersedes` optionally points at the `doc_id` this one replaces.
    `scope` is 'real' (licensed material, `local_only`) or 'synthetic' (safe to commit).
    """

    source_file: str
    title: str
    doc_type: str
    doc_id: str
    last_updated: str | None
    version_label: str | None
    blocks: list[Block] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # real problems: review them
    infos: list[str] = field(default_factory=list)  # verified harmless quirks of the source
    page_count: int = 0
    date_confirmed: bool = True
    tables: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION
    parser_version: str = PARSER_VERSION
    source_sha256: str = ""
    scope: str = REAL
    local_only: bool = True
    doc_family: str = ""
    version: str = ""
    effective_date: str | None = None
    supersedes: str | None = None
    source_url: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in DOC_SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Rebuild from JSON; keys added in later schemas fall back to safe defaults.

        A payload without `schema_version` predates versioning, so it gets 0 and the parse
        cache treats it as stale.
        """
        scope = data.get("scope", REAL)
        return cls(
            source_file=data["source_file"],
            title=data["title"],
            doc_type=data["doc_type"],
            doc_id=data["doc_id"],
            last_updated=data.get("last_updated"),
            version_label=data.get("version_label"),
            blocks=[Block.from_dict(b) for b in data.get("blocks", [])],
            warnings=list(data.get("warnings", [])),
            infos=list(data.get("infos", [])),
            page_count=data.get("page_count", 0),
            date_confirmed=data.get("date_confirmed", True),
            tables=list(data.get("tables", [])),
            schema_version=data.get("schema_version", 0),
            parser_version=data.get("parser_version", ""),
            source_sha256=data.get("source_sha256", ""),
            scope=scope,
            local_only=data.get("local_only", scope == REAL),
            doc_family=data.get("doc_family", ""),
            version=data.get("version", ""),
            effective_date=data.get("effective_date"),
            supersedes=data.get("supersedes"),
            source_url=data.get("source_url"),
        )

    def table_rows(self) -> list[Block]:
        """All blocks that came out of tables (rows or tri-state cell items)."""
        return [b for b in self.blocks if b.kind == "table_row"]

    def empty_faq_count(self) -> int:
        questions = (b for b in self.blocks if b.kind == "faq_question")
        return sum(1 for b in questions if b.meta.get("empty_answer"))
