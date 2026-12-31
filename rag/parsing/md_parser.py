"""Markdown -> `ParsedDocument`, for the synthetic corpus.

Produces the same `Block` kinds as the PDF parser: headings (with `section_path`), paragraphs,
`list_item`s, `table_row`s for pipe tables and `callout`s for blockquotes. Contract-style
sub-clauses are the one Markdown-specific feature: a line starting `(a)` is a clause under
the current numbered section, and a bulleted or indented `(i)` is a sub-clause of the last
`(a)`. Each gets `meta['clause_ref']`, e.g. '6(c)' and '6(c)(ii)'.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from rag.constants import REAL, SYNTHETIC
from rag.parsing.clause_refs import HeadingRefs
from rag.parsing.files import file_sha256
from rag.parsing.frontmatter import FrontMatterError, split_front_matter
from rag.parsing.models import DOC_TYPES, Block, ParsedDocument

# Front-matter fields every synthetic document must carry (the audit enforces this).
REQUIRED_FIELDS = ("doc_id", "title", "doc_type", "version", "effective_date", "synthetic")

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_CLAUSE = re.compile(r"^(?P<indent>\s*)(?P<bullet>[-*+]\s+)?\((?P<label>[a-z]{1,5}|\d{1,2})\)\s+\S")
_BULLET = re.compile(r"^(?P<indent>\s*)[-*+]\s+(?P<text>\S.*)$")
_ORDERED = re.compile(r"^(?P<indent>\s*)(?P<number>\d{1,3})[.)]\s+(?P<text>\S.*)$")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])")
_SEPARATOR_CELL = re.compile(r"^:?-{2,}:?$")
_DATE_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def plain(text: str) -> str:
    """Drop `**bold**` / `*italic*` markers; the chunker wants clean prose."""
    return _ITALIC.sub(r"\1", _BOLD.sub(r"\1", text)).strip()


def derive_family(doc_id: str) -> str:
    """'agreement__acme-seller-agreement__2026-01-15' / 'acme-seller-agreement-2026-01-15'."""
    parts = doc_id.split("__")
    core = parts[1] if len(parts) == 3 else doc_id
    return _DATE_SUFFIX.sub("", core)


def _iso_or_none(value: object) -> str | None:
    if isinstance(value, str) and _ISO.match(value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None
    return None


def _split_row(line: str) -> list[str]:
    cells = re.split(r"(?<!\\)\|", line.strip())
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return [plain(c.replace("\\|", "|")) for c in cells]


@dataclass
class _OpenText:
    """A paragraph or list item that may still grow by continuation lines."""

    kind: str
    parts: list[str]
    meta: dict[str, Any] = field(default_factory=dict)
    line: int = 0


class _Builder:
    """Walks body lines once; keeps the heading stack, the open text unit and table counters."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.tables: list[dict[str, Any]] = []
        self.h1: str | None = None
        self._path: list[tuple[int, str]] = []
        self._refs = HeadingRefs()
        self._clause = ""  # ref of the last top-level (a)-style clause
        self._open: _OpenText | None = None
        self._quote: list[str] = []
        self._quote_line = 0
        self._table: list[tuple[int, str]] = []

    # ---- helpers ---------------------------------------------------------------------------
    def _section(self) -> list[str]:
        return [title for _, title in self._path]

    def _add(self, kind: str, text: str, line: int, meta: dict[str, Any] | None = None) -> None:
        self.blocks.append(Block(kind, text, self._section(), 1, 1, {**(meta or {}), "line": line}))

    def _flush_text(self) -> None:
        if self._open is not None:
            unit, self._open = self._open, None
            self._add(unit.kind, plain(" ".join(unit.parts)), unit.line, unit.meta)

    def _flush_quote(self) -> None:
        if self._quote:
            label = "Note" if self._path else "Disclaimer"
            self._add("callout", plain(" ".join(self._quote)), self._quote_line, {"label": label})
            self._quote = []

    def flush(self) -> None:
        self._flush_text()
        self._flush_quote()
        self._flush_table()

    # ---- elements --------------------------------------------------------------------------
    def heading(self, level: int, text: str, line: int) -> None:
        self.flush()
        text = plain(text)
        if level == 1 and self.h1 is None:
            self.h1 = text
            return
        while self._path and self._path[-1][0] >= level:
            self._path.pop()
        self._path.append((level, text))
        meta: dict[str, Any] = {"level": level}
        self._clause = ""
        ref = self._refs.ref_for(level, text)
        if ref:
            meta["clause_ref"] = ref
        self._add("heading", text, line, meta)

    def clause(self, match: re.Match[str], line_text: str, line: int) -> None:
        self.flush()
        label = match.group("label")
        sub = bool(match.group("bullet")) or bool(match.group("indent"))
        parent = (self._clause or self._refs.current) if sub else self._refs.current
        ref = f"{parent}({label})"
        if not sub:
            self._clause = ref
        text = line_text.strip()
        if match.group("bullet"):
            text = text[len(match.group("bullet").strip()) :].strip()
        meta = {"level": 2 if sub else 1, "marker": "number", "number": label, "clause_ref": ref}
        self._open = _OpenText("list_item", [text], meta, line)

    def list_item(self, level: int, marker: str, text: str, line: int, number: str = "") -> None:
        self.flush()
        meta: dict[str, Any] = {"level": level, "marker": marker}
        if number:
            meta["number"] = number
        self._open = _OpenText("list_item", [text], meta, line)

    def text_line(self, text: str, line: int) -> None:
        if self._open is not None:
            self._open.parts.append(text.strip())
            return
        self.flush()
        self._open = _OpenText("paragraph", [text.strip()], {}, line)

    def quote_line(self, text: str, line: int) -> None:
        self._flush_text()
        self._flush_table()
        if not self._quote:
            self._quote_line = line
        if text.strip():
            self._quote.append(text.strip())

    def table_line(self, text: str, line: int) -> None:
        self._flush_text()
        self._flush_quote()
        self._table.append((line, text))

    def _flush_table(self) -> None:
        if not self._table:
            return
        rows = [(n, _split_row(t)) for n, t in self._table]
        self._table = []
        has_separator = len(rows) > 1 and all(_SEPARATOR_CELL.match(c) for c in rows[1][1] if c)
        header = rows[0][1]
        if not header:
            return
        body = rows[2:] if has_separator else rows[1:]
        section = self._section()
        title = section[-1] if section else " / ".join(h for h in header if h)
        table_id = len(self.tables)
        for index, (line, cells) in enumerate(body):
            cells = (cells + [""] * len(header))[: len(header)]
            key = cells[0] or f"row {index + 1}"
            parts = zip(header[1:], cells[1:], strict=True)
            text = "; ".join(f"{h}: {c}" if h else c for h, c in parts if c)
            meta = {
                "table_id": table_id,
                "table_title": title,
                "mode": "rows",
                "header": header,
                "row_index": index,
                "row_key": key,
                "cells": dict(zip(header, cells, strict=True)),
            }
            self._add("table_row", f"[Table: {title} | Row: {key}] {text}", line, meta)
        self.tables.append(
            {
                "id": table_id,
                "title": title,
                "header": header,
                "mode": "rows",
                "pages": [1, 1],
                "rows": len(body),
                "source": "md",
            }
        )


def _walk(body: str, first_line: int) -> _Builder:
    builder = _Builder()
    for number, raw in enumerate(body.splitlines(), start=first_line):
        stripped = raw.strip()
        if not stripped:
            builder.flush()
        elif heading := _HEADING.match(raw):
            builder.heading(len(heading.group(1)), heading.group(2), number)
        elif stripped.startswith(">"):
            builder.quote_line(stripped.lstrip(">"), number)
        elif stripped.startswith("|"):
            builder.table_line(stripped, number)
        elif clause := _CLAUSE.match(raw):
            builder.clause(clause, raw, number)
        elif bullet := _BULLET.match(raw):
            level = 2 if bullet.group("indent") else 1
            builder.list_item(level, "bullet", bullet.group("text"), number)
        elif ordered := _ORDERED.match(raw):
            level = 2 if ordered.group("indent") else 1
            number_text = ordered.group("number")
            builder.list_item(level, "number", ordered.group("text"), number, number_text)
        else:
            builder.text_line(raw, number)
    builder.flush()
    return builder


def _metadata_warnings(fields: dict[str, Any]) -> list[str]:
    warnings = [f"front matter missing {name!r}" for name in REQUIRED_FIELDS if name not in fields]
    doc_type = fields.get("doc_type")
    if doc_type is not None and doc_type not in DOC_TYPES:
        warnings.append(f"front matter doc_type {doc_type!r} is not one of {DOC_TYPES}")
    raw_date = fields.get("effective_date")
    if raw_date is not None and _iso_or_none(raw_date) is None:
        warnings.append(f"front matter effective_date {raw_date!r} is not an ISO date")
    return warnings


def parse_markdown(path: str | Path) -> ParsedDocument:
    """Parse one Markdown document with front matter (never raises on odd content)."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    try:
        fields, body, first_line = split_front_matter(raw)
        warnings = _metadata_warnings(fields)
    except FrontMatterError as exc:
        fields, body, first_line = {}, raw, 1
        warnings = [f"front matter unreadable: {exc}"]
    builder = _walk(body, first_line)

    doc_id = str(fields.get("doc_id") or path.stem)
    effective = _iso_or_none(fields.get("effective_date"))
    synthetic = fields.get("synthetic") is True
    title = str(fields.get("title") or builder.h1 or "")
    if not title:
        warnings.append("no title found in front matter or H1")
    if not synthetic:
        warnings.append("front matter does not say 'synthetic: true'")
    version = str(fields.get("version") or effective or "undated")
    doc_type = str(fields.get("doc_type") or "policy")
    return ParsedDocument(
        source_file=path.name,
        title=title,
        doc_type=doc_type,
        doc_id=doc_id,
        last_updated=effective,
        version_label=version,
        blocks=builder.blocks,
        warnings=warnings,
        page_count=1,
        date_confirmed=effective is not None,
        tables=builder.tables,
        source_sha256=file_sha256(path),
        scope=SYNTHETIC if synthetic else REAL,
        local_only=not synthetic,
        doc_family=str(fields.get("doc_family") or derive_family(doc_id)),
        version=version,
        effective_date=effective,
        supersedes=str(fields["supersedes"]) if fields.get("supersedes") else None,
        source_url=str(fields["source_url"]) if fields.get("source_url") else None,
    )
