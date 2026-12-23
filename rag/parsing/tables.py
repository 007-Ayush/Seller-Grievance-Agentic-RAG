"""Table assembly: merge fragments across pages and render rows as self-contained text.

Why rows are rendered as standalone lines: a retrieved chunk is read without its neighbours,
so each row/cell must carry its own table title and column label, e.g.
`[Table: Policy basics | Column: Allowed] Firearm cleaning kits`.

Two shapes occur in the corpus:
* **columns** - a single band whose columns are lists (tri-state Prohibited / Allowed with
  restriction / Allowed tables). Every bullet becomes its own line labelled with its column.
* **rows**    - one band per record (status table, 8-metric standards table, fee schedule).
  Every record becomes one line `[Table: t | Row: key] Header: value; ...`.
"""

import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from rag.parsing.grids import Grid
from rag.parsing.layout import Line, cluster_values, join_lines
from rag.parsing.models import Block

LEVEL_TOL = 3.0
EDGE_TOL = 8.0
# A wrapped line sits one line-height below its predecessor; a paragraph break is further.
WRAP_MAX_LINE_HEIGHTS = 1.45

_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_PORTION = re.compile(r"portion of", re.I)
_PRICE_BRACKET = re.compile(r"for items with a total sales price|sales price (?:of|between)", re.I)
_EXCEPTION = re.compile(r"\b(?:all other|except|excluding|other than)\b", re.I)
_RATE_HEADER = re.compile(r"fee|rate|percent|commission", re.I)
# Column headers of the policy tables whose columns are independent bullet lists.
STATE_HEADERS = frozenset(
    {"prohibited", "allowed", "allowed with restriction", "allowed with restrictions", "required"}
)
# A plain line that opens with a percentage starts a new rate clause ("10% for items ..."),
# even when the line spacing looks like a wrapped sentence.
_RATE_LINE_START = re.compile(r"^\d+(?:\.\d+)?\s*%")


def classify_rate_type(text: str) -> str:
    """Classify a referral-fee cell.

    Heuristic (documented because fee maths depends on it):
    * `tiered_marginal` - "X% for the portion ... up to $N; Y% for the portion above": each
      rate applies only to the slice of the price in its band (like income-tax brackets).
    * `tiered_cliff`    - "X% for items with a total sales price of $N or less; Y% above": the
      item's whole price picks one rate, so the fee jumps at the break point.
    * `mixed`           - several rates that fit neither pattern, or a tiered rate with an
      exception ("... all other categories 8%", printer cartridges, ...).
    * `flat`            - exactly one percentage.
    * `unknown`         - no percentage found (caller emits a warning).
    """
    n_rates = len(_PERCENT.findall(text))
    marginal, cliff = bool(_PORTION.search(text)), bool(_PRICE_BRACKET.search(text))
    if n_rates == 0:
        return "unknown"
    if marginal and cliff:
        return "mixed"
    if marginal:
        return "mixed" if _EXCEPTION.search(text) else "tiered_marginal"
    if cliff:
        return "tiered_cliff"
    return "flat" if n_rates == 1 else "mixed"


@dataclass
class TableRegion:
    """One table fragment on one page: its grid and the lines in each cell."""

    grid: Grid
    cells: list[list[list[Line]]]  # [band][col] -> lines

    @property
    def page(self) -> int:
        return self.grid.page


@dataclass
class TableRow:
    cells: list[list[Line]]
    page_start: int
    page_end: int


@dataclass
class LogicalTable:
    """A table after cross-page merging: one header, one `TableRow` per record."""

    id: int
    title: str
    section_path: list[str]
    header: list[str]
    x_edges: list[float]
    page_start: int
    source: str
    rows: list[TableRow] = field(default_factory=list)
    last_page: int = 0
    reaches_bottom: bool = False
    open_row: bool = False  # last row touches the page bottom and may continue next page
    warnings: list[str] = field(default_factory=list)
    infos: list[str] = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return len(self.header)

    def note_empty(self, message: str, warnings: list[str], infos: list[str]) -> None:
        """File an empty-cell note under `warnings` or `infos`.

        In a ruled/native grid the cell rectangle is exact, so a cell without text lines is
        empty in the source (text is never dropped: it lands in a neighbouring cell or in the
        body). That is information. Only a guessed (borderless) grid can lose text, so only
        there is an empty cell a warning.
        """
        (warnings if self.source == "header" else infos).append(message)


@dataclass
class Item:
    """One bullet (or plain paragraph) inside a cell, with its nesting parent."""

    text: str
    level: int  # 0 = plain text, 1.. = bullet nesting depth within the cell
    x0: float
    last: Line
    page_start: int
    page_end: int
    parent: int | None = None
    has_children: bool = False
    bullet_x: float | None = None


def _band_text(band: list[list[Line]]) -> list[str]:
    return [join_lines([ln.text for ln in cell]) for cell in band]


def _is_blank(band: list[list[Line]]) -> bool:
    return not any(cell for cell in band)


def _norm(texts: list[str]) -> list[str]:
    return [t.strip().lower() for t in texts]


def _continues_item(item: Item, line: Line) -> bool:
    # a wrapped bullet may return either to the text indent or all the way to the dot
    indents = [item.x0] + ([item.bullet_x] if item.bullet_x is not None else [])
    if _RATE_LINE_START.match(line.text) or all(abs(line.x0 - x) > LEVEL_TOL for x in indents):
        return False
    if item.level == 0 and item.text.endswith(":"):
        return False  # a finished label; what follows is its content
    if line.page != item.last.page:
        return True
    return line.y0 - item.last.y0 <= WRAP_MAX_LINE_HEIGHTS * item.last.height


def cell_items(lines: list[Line]) -> list[Item]:
    """Split a cell into items (a bullet dot starts a new item) and link nesting parents."""
    xs = cluster_values([ln.bullet.x for ln in lines if ln.bullet], LEVEL_TOL)
    items: list[Item] = []
    for ln in lines:
        if ln.bullet:
            level = 1 + min(range(len(xs)), key=lambda i: abs(xs[i] - ln.bullet.x))
            items.append(Item(ln.text, level, ln.x0, ln, ln.page, ln.page, bullet_x=ln.bullet.x))
        elif items and _continues_item(items[-1], ln):
            last = items[-1]
            last.text = join_lines([last.text, ln.text])
            last.last, last.page_end = ln, ln.page
        else:
            items.append(Item(ln.text, 0, ln.x0, ln, ln.page, ln.page))
    stack: list[int] = []
    for idx, item in enumerate(items):
        while stack and items[stack[-1]].level >= item.level:
            stack.pop()
        if stack:
            item.parent = stack[-1]
            items[stack[-1]].has_children = True
        stack.append(idx)
    return items


def item_full_text(items: list[Item], idx: int) -> str:
    """The item prefixed by its ancestors, so a nested bullet reads on its own."""
    chain = [items[idx].text]
    parent = items[idx].parent
    while parent is not None:
        chain.append(items[parent].text)
        parent = items[parent].parent
    return " ".join(reversed(chain))


def cell_text(lines: list[Line]) -> str:
    """Flatten a cell to one string: bullets joined by '; ', group labels kept inline."""
    out = ""
    for item in cell_items(lines):
        text = item.text
        if item.has_children and not text.endswith(":"):
            text += ":"
        if not out:
            out = text
        else:
            out += (" " if out.endswith(":") else "; ") + text
    return out


class TableTracker:
    """Collects page fragments and stitches continuations into `LogicalTable`s."""

    def __init__(self) -> None:
        self.tables: list[LogicalTable] = []

    def _continued(self, grid: Grid) -> LogicalTable | None:
        prev = self.tables[-1] if self.tables else None
        if (
            prev is not None
            and prev.last_page == grid.page - 1
            and prev.reaches_bottom
            and grid.reaches_top
            and len(prev.x_edges) == len(grid.x_edges)
            and all(abs(a - b) <= EDGE_TOL for a, b in zip(prev.x_edges, grid.x_edges, strict=True))
        ):
            return prev
        return None

    def add(self, region: TableRegion, section_path: list[str]) -> int:
        """Register a fragment; returns the id of the logical table it belongs to."""
        grid = region.grid
        bands = [b for b in region.cells if not _is_blank(b)]
        table = self._continued(grid)
        if table is None:
            header = _band_text(bands[0]) if bands else [""] * grid.n_cols
            title = section_path[-1] if section_path else ""
            table = LogicalTable(
                id=len(self.tables),
                title=title,
                section_path=list(section_path),
                header=header,
                x_edges=grid.x_edges,
                page_start=grid.page,
                source=grid.source,
            )
            if not all(header):
                table.note_empty(
                    f"page {grid.page}: table header has empty cells", table.warnings, table.infos
                )
            self.tables.append(table)
            body = bands[1:]
        else:
            body = bands
            if bands and _norm(_band_text(bands[0])) == _norm(table.header):
                body = bands[1:]
            elif bands:
                # Chrome prints <thead> once; a continuation that matches the previous
                # page's columns is expected to start without it.
                table.infos.append(f"page {grid.page}: continuation without repeated header")
        self._merge(table, body, grid.page)
        table.last_page = grid.page
        table.reaches_bottom = grid.reaches_bottom
        last_band = region.cells[-1] if region.cells else []
        table.open_row = grid.reaches_bottom and bool(body) and not _is_blank(last_band)
        return table.id

    @staticmethod
    def _continues_open_row(table: LogicalTable, band: list[list[Line]]) -> bool:
        """Is `band` the tail of the row the page break cut in two?

        A list-style table is one big row (its cells are bullet lists), so anything after
        the break continues it. In a record table a cut row's key cell is empty (printed in
        full before the break) or resumes mid-sentence in lower case; a capitalised key
        cell starts a fresh row.
        """
        if len(table.rows) == 1:
            return True
        key = cell_text(band[0]) if band else ""
        return not key or key[0].islower()

    def _merge(self, table: LogicalTable, body: list[list[list[Line]]], page: int) -> None:
        for idx, band in enumerate(body):
            if idx == 0 and table.open_row and table.rows and self._continues_open_row(table, band):
                row = table.rows[-1]  # the row that was cut by the page break
                for col, cell in enumerate(band):
                    row.cells[col].extend(cell)
                row.page_end = page
            else:
                table.rows.append(TableRow([list(c) for c in band], page, page))


def _label(table: LogicalTable) -> str:
    return table.title or " / ".join(h for h in table.header if h) or f"table {table.id}"


def _base_meta(table: LogicalTable, mode: str) -> dict[str, Any]:
    return {
        "table_id": table.id,
        "table_title": _label(table),
        "mode": mode,
        "header": list(table.header),
    }


def _columns_blocks(table: LogicalTable) -> list[Block]:
    blocks: list[Block] = []
    for col, header in enumerate(table.header):
        lines = [ln for row in table.rows for ln in row.cells[col]]
        if not header:
            continue
        items = cell_items(lines)
        for idx, item in enumerate(items):
            if item.has_children:
                continue
            text = item_full_text(items, idx)
            meta = _base_meta(table, "columns") | {
                "column": header,
                "item": text,
                "own_text": item.text,
                "level": item.level,
            }
            blocks.append(
                Block(
                    "table_row",
                    f"[Table: {_label(table)} | Column: {header}] {text}",
                    [*table.section_path, header],
                    item.page_start,
                    item.page_end,
                    meta,
                )
            )
    # Emitted column by column above; reading order follows the pages, so a table that spans
    # pages 5-7 does not jump back to page 5 for each new column (stable: columns and item
    # order survive within a page).
    blocks.sort(key=lambda b: b.page_start)
    return blocks


def _rows_blocks(
    table: LogicalTable, rate_types: bool, warnings: list[str], infos: list[str]
) -> list[Block]:
    """One block per record; appends to `warnings` / `infos` (empty cells, odd rates)."""
    rate_col = next(
        (i for i in range(table.n_cols - 1, 0, -1) if _RATE_HEADER.search(table.header[i])), None
    )
    blocks: list[Block] = []
    for index, row in enumerate(table.rows):
        texts = [cell_text(cell) for cell in row.cells]
        key = texts[0] or f"row {index + 1}"
        for col, text in enumerate(texts):
            if not text and table.header[col]:
                msg = f"table '{_label(table)}' row '{key}': empty '{table.header[col]}'"
                table.note_empty(msg, warnings, infos)
        parts = zip(table.header[1:], texts[1:], strict=True)
        body = "; ".join(f"{h}: {t}" if h else t for h, t in parts if t)
        meta = _base_meta(table, "rows") | {
            "row_index": index,
            "row_key": key,
            "cells": dict(zip(table.header, texts, strict=True)),
        }
        if rate_types and rate_col is not None:
            rate = texts[rate_col]
            meta |= {
                "category": key,
                "rate": rate,
                "rate_type": classify_rate_type(rate),
                "percentages": [float(p.rstrip("% ").strip()) for p in _PERCENT.findall(rate)],
            }
            if meta["rate_type"] == "unknown":
                warnings.append(f"fee row '{key}': no percentage found in rate cell")
        blocks.append(
            Block(
                "table_row",
                f"[Table: {_label(table)} | Row: {key}] {body}",
                list(table.section_path),
                row.page_start,
                row.page_end,
                meta,
            )
        )
    return blocks


def _is_state_table(table: LogicalTable) -> bool:
    """True when every header is a policy state, i.e. the columns are lists, not records.

    Ruled tri-state grids may be cut into several bands by cell borders; reading those
    bands as records would pair unrelated bullets across columns.
    """
    names = [h.strip().lower() for h in table.header if h]
    return bool(names) and all(name in STATE_HEADERS for name in names)


class TableBlocks(NamedTuple):
    """A rendered table: its blocks, real problems (`warnings`) and harmless facts (`infos`)."""

    blocks: list[Block]
    warnings: list[str]
    infos: list[str]


def table_blocks(table: LogicalTable, rate_types: bool = False) -> TableBlocks:
    """Render a finished table as `table_row` blocks."""
    name = f"table '{_label(table)}'"
    warnings = [f"{name}: {w}" for w in table.warnings]
    infos = [f"{name}: {i}" for i in table.infos]
    if table.n_cols == 0:
        return TableBlocks([], [*warnings, f"{name}: 0 detected columns"], infos)
    if table.n_cols >= 2 and (len(table.rows) == 1 or _is_state_table(table)):
        blocks = _columns_blocks(table)
        for header in table.header:
            if header and not any(b.meta["column"] == header for b in blocks):
                warnings.append(f"{name}: column '{header}' is empty")
    else:
        blocks = _rows_blocks(table, rate_types, warnings, infos)
    if not blocks:
        warnings.append(f"{name}: produced no rows")
    return TableBlocks(blocks, warnings, infos)


def table_summary(table: LogicalTable, blocks: list[Block]) -> dict[str, Any]:
    return {
        "id": table.id,
        "title": _label(table),
        "header": list(table.header),
        "mode": blocks[0].meta["mode"] if blocks else None,
        "pages": [table.page_start, table.last_page],
        "rows": len(blocks),
        "source": table.source,
    }
