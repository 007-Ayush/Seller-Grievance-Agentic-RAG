"""The corpus manifest: one `CorpusEntry` per document, built from files + parse cache + SOURCES.md.

Versioning convention: `doc_family` names a document across versions, `version` +
`effective_date` order them, `supersedes` optionally names the `doc_id` replaced. Real
documents use their last-updated ISO date as the version; synthetic ones state it in front
matter. `is_latest` marks the newest version per family.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Self

from rag.constants import REAL
from rag.corpus.dedup import DedupReport, find_duplicates
from rag.corpus.inventory import MISSING, STALE, CorpusPaths, FileFacts, Inventory, gather
from rag.corpus.sources import SourceRow, is_placeholder, read_sources
from rag.parsing.models import ParsedDocument

MANIFEST_VERSION = 1


@dataclass
class CorpusEntry:
    doc_id: str
    doc_family: str
    canonical_name: str
    file: str  # relative to the corpus root, e.g. 'real/WFS Fees.pdf'
    scope: str
    local_only: bool
    doc_type: str
    title: str
    last_updated: str | None
    version: str
    effective_date: str | None
    date_confirmed: bool
    source_url: str | None
    retrieved_on: str | None
    terms_checked: bool | None  # None: no SOURCES.md row
    sha256: str
    size_bytes: int
    pages: int
    parse_status: str  # fresh | outdated | stale | missing (see rag.corpus.inventory)
    parser_version: str
    duplicate_blocks: int = 0
    supersedes: str | None = None
    is_latest: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class Manifest:
    entries: list[CorpusEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": MANIFEST_VERSION,
            "entries": [e.to_dict() for e in self.entries],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", "utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls([CorpusEntry.from_dict(e) for e in data["entries"]])

    def families(self) -> dict[str, list[CorpusEntry]]:
        grouped: dict[str, list[CorpusEntry]] = {}
        for entry in self.entries:
            grouped.setdefault(entry.doc_family, []).append(entry)
        return grouped


def _natural(version: str) -> tuple[tuple[int, int | str], ...]:
    """'1.10' > '1.9'; digits compare as numbers, words as lower-case text."""
    parts = re.findall(r"\d+|[A-Za-z]+", version)
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in parts)


def _rank(entry: CorpusEntry) -> tuple[Any, ...]:
    date = entry.effective_date or entry.last_updated or ""
    return (date, _natural(entry.version), entry.doc_id)


def mark_latest(entries: list[CorpusEntry]) -> None:
    """Set `is_latest`: newest per family, and never a document another one supersedes."""
    superseded = {e.supersedes for e in entries if e.supersedes}
    by_family: dict[str, list[CorpusEntry]] = {}
    for entry in entries:
        by_family.setdefault(entry.doc_family, []).append(entry)
    for members in by_family.values():
        newest = max(members, key=_rank)
        for entry in members:
            entry.is_latest = entry is newest and entry.doc_id not in superseded


def _entry(facts: FileFacts, row: SourceRow | None, dupes: dict[str, int]) -> CorpusEntry:
    ident = facts.identity()
    doc: ParsedDocument | None = facts.cached
    scope = doc.scope if doc else facts.declared_scope
    url = (doc.source_url if doc else None) or (row.source_url if row else "")
    retrieved = row.retrieved_on if row else ""
    return CorpusEntry(
        doc_id=ident.doc_id,
        doc_family=ident.doc_family,
        canonical_name=facts.canonical_filename() or "",
        file=facts.rel,
        scope=scope,
        local_only=doc.local_only if doc else scope == REAL,
        doc_type=ident.doc_type,
        title=ident.title,
        last_updated=doc.last_updated if doc else None,
        version=doc.version if doc else "",
        effective_date=doc.effective_date if doc else None,
        date_confirmed=doc.date_confirmed if doc else False,
        source_url=None if is_placeholder(url) else url,
        retrieved_on=None if is_placeholder(retrieved) else retrieved,
        terms_checked=row.terms_ok if row else None,
        sha256=facts.sha256,
        size_bytes=facts.size_bytes,
        pages=doc.page_count if doc else 0,
        parse_status=facts.cache_state if doc else MISSING,
        parser_version=doc.parser_version if doc else "",
        duplicate_blocks=dupes.get(ident.doc_id, 0),
        supersedes=doc.supersedes if doc else None,
        notes=row.notes if row else "",
    )


def dedup_inputs(inventory: Inventory) -> list[ParsedDocument]:
    """Parsed documents of files that exist (stale outputs describe a different source)."""
    return [f.cached for f in inventory.files if f.cached is not None and f.cache_state != STALE]


def build_manifest(
    paths: CorpusPaths, inventory: Inventory | None = None
) -> tuple[Manifest, DedupReport]:
    inventory = inventory or gather(paths)
    report = find_duplicates(dedup_inputs(inventory))
    counts = report.counts()
    rows = read_sources(paths.sources).by_file()
    entries = [_entry(f, rows.get(f.name), counts) for f in inventory.files if f.supported]
    mark_latest(entries)
    return Manifest(entries), report


def select_documents(
    manifest: Manifest,
    scope: str | None = None,
    doc_types: Iterable[str] | None = None,
    latest_only: bool = True,
) -> list[CorpusEntry]:
    """Entries to ingest: e.g. `scope='synthetic'` is the shareable, synthetic-only demo mode."""
    wanted = set(doc_types) if doc_types is not None else None
    return [
        e
        for e in manifest.entries
        if (scope is None or e.scope == scope)
        and (wanted is None or e.doc_type in wanted)
        and (not latest_only or e.is_latest)
    ]
