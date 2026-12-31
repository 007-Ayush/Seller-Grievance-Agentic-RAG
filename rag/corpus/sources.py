"""SOURCES.md: read the table robustly, and append skeleton rows for undocumented files.

Append-only by design: existing rows (and the italic example row) are never edited, moved or
deleted, so hand-written provenance can never be lost by a sync.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from rag.constants import SYNTHETIC
from rag.corpus.inventory import CorpusPaths, FileFacts, gather
from rag.parsing.dispatch import parse_file
from rag.parsing.models import ParsedDocument

PLACEHOLDER = "TODO"
NOT_APPLICABLE = "n/a"
HEADER = (
    "| File | Title | doc_type | Source URL | Retrieved on | Version / effective date "
    "| Terms of use checked (Y/N) | Notes |"
)
SEPARATOR = "|---|---|---|---|---|---|---|---|"

# header keyword (matched at the start of the lower-cased header cell) -> SourceRow field
_COLUMNS = (
    ("file", "file"),
    ("title", "title"),
    ("doc_type", "doc_type"),
    ("source url", "source_url"),
    ("retrieved", "retrieved_on"),
    ("version", "version"),
    ("terms", "terms_checked"),
    ("notes", "notes"),
)
_FIELDS = tuple(f for _, f in _COLUMNS)
_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_BACKTICKED = re.compile(r"`([^`]+)`")


@dataclass
class SourceRow:
    file: str = ""
    title: str = ""
    doc_type: str = ""
    source_url: str = ""
    retrieved_on: str = ""
    version: str = ""
    terms_checked: str = ""
    notes: str = ""
    is_example: bool = False

    @property
    def has_url(self) -> bool:
        return not is_placeholder(self.source_url)

    @property
    def terms_ok(self) -> bool:
        return self.terms_checked.strip(" *_").lower() in ("y", "yes")

    def to_markdown(self) -> str:
        cells = [getattr(self, f).replace("|", "\\|") for f in _FIELDS]
        return "| " + " | ".join(cells) + " |"


@dataclass
class SourcesTable:
    rows: list[SourceRow]
    last_row_line: int | None  # index of the last table line (None: there is no table yet)

    def by_file(self) -> dict[str, SourceRow]:
        return {r.file: r for r in self.rows if not r.is_example}


def is_placeholder(value: str) -> bool:
    """Blank, TODO/TBD or n/a: no real value has been recorded yet."""
    cleaned = value.strip(" *_`").lower()
    return cleaned in ("", "todo", "tbd", "-") or cleaned.startswith("n/a")


def _cells(line: str) -> list[str]:
    parts = _CELL_SPLIT.split(line.strip())
    parts = parts[1:] if parts and not parts[0].strip() else parts
    parts = parts[:-1] if parts and not parts[-1].strip() else parts
    return [p.replace("\\|", "|").strip() for p in parts]


def _file_name(cell: str) -> str:
    """'`a.pdf`' -> 'a.pdf'; an italic example cell keeps the name it quotes in backticks."""
    quoted = _BACKTICKED.search(cell)
    return (quoted.group(1) if quoted else cell).strip(" *_")


def _column_map(header: list[str]) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for index, cell in enumerate(header):
        lowered = cell.lower().strip(" *_")
        field = next((f for key, f in _COLUMNS if lowered.startswith(key)), None)
        if field and field not in mapping.values():
            mapping[index] = field
    return mapping


def _is_separator(line: str) -> bool:
    cells = _cells(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def _is_header(line: str) -> bool:
    cells = _cells(line) if line.lstrip().startswith("|") else []
    return bool(cells) and cells[0].lower().strip(" *_") == "file"


def parse_sources(text: str) -> SourcesTable:
    """Find the table whose first header cell is 'File'; tolerate padding, ragged rows, `code`."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _is_header(line)), None)
    if start is None:
        return SourcesTable([], None)
    header = _cells(lines[start])
    mapping = _column_map(header)
    rows: list[SourceRow] = []
    last = start
    index = start + 1
    if index < len(lines) and _is_separator(lines[index]):
        last = index
        index += 1
    while index < len(lines) and lines[index].lstrip().startswith("|"):
        cells = _cells(lines[index])
        values = {field: cells[i] if i < len(cells) else "" for i, field in mapping.items()}
        raw_file = values.get("file", "")
        values["file"] = _file_name(raw_file)
        is_example = raw_file.strip().startswith("*") and "example" in raw_file.lower()
        rows.append(SourceRow(**values, is_example=is_example))
        last = index
        index += 1
    return SourcesTable(rows, last)


def read_sources(path: Path) -> SourcesTable:
    if not path.is_file():
        return SourcesTable([], None)
    return parse_sources(path.read_text(encoding="utf-8"))


def _version_text(doc: ParsedDocument) -> str:
    if doc.scope == SYNTHETIC:
        return f"v{doc.version}, effective {doc.effective_date or PLACEHOLDER}"
    date = doc.last_updated or PLACEHOLDER
    extra = f", {doc.version_label}" if doc.version_label and doc.version_label != date else ""
    return f"last updated {date}{extra}"


def skeleton_row(name: str, doc: ParsedDocument) -> SourceRow:
    """A row to be completed by hand. Synthetic files have no origin, so URL/terms are n/a."""
    synthetic = doc.scope == SYNTHETIC
    return SourceRow(
        file=f"`{name}`",
        title=doc.title,
        doc_type=doc.doc_type,
        source_url=NOT_APPLICABLE if synthetic else PLACEHOLDER,
        retrieved_on=NOT_APPLICABLE if synthetic else PLACEHOLDER,
        version=_version_text(doc),
        terms_checked=NOT_APPLICABLE if synthetic else "N",
        notes="Synthetic (fictional) document" if synthetic else "",
    )


def append_rows(text: str, table: SourcesTable, rows: list[SourceRow]) -> str:
    """`text` with `rows` added right after the table (or a new table at the end)."""
    if not rows:
        return text
    new_lines = [r.to_markdown() for r in rows]
    lines = text.splitlines(keepends=True)
    if table.last_row_line is None:
        prefix = "" if not text or text.endswith("\n") else "\n"
        block = "\n".join([HEADER, SEPARATOR, *new_lines])
        return f"{text}{prefix}\n{block}\n"
    at = table.last_row_line + 1
    if not lines[at - 1].endswith("\n"):
        lines[at - 1] += "\n"
    lines[at:at] = [f"{line}\n" for line in new_lines]
    return "".join(lines)


def _document(facts: FileFacts) -> ParsedDocument:
    return facts.cached if facts.cached is not None else parse_file(facts.path)


def sync_sources(paths: CorpusPaths, *, write: bool = True) -> list[str]:
    """Append a skeleton row for each corpus file that has none; return the names added."""
    text = paths.sources.read_text(encoding="utf-8") if paths.sources.is_file() else ""
    table = parse_sources(text)
    known = set(table.by_file())
    missing = [f for f in gather(paths).files if f.supported and f.name not in known]
    rows = [skeleton_row(f.name, _document(f)) for f in missing]
    if rows and write:
        paths.sources.write_text(append_rows(text, table, rows), encoding="utf-8")
    return [f.name for f in missing]
