"""Render a parsed table row as a stand-alone line: `[column header | value] ...`.

A retrieved row is read without its table, so every value carries its column label. Two shapes
come out of the parser (see `rag.parsing.tables`): `columns` (tri-state policy tables whose
columns are bullet lists) and `rows` (one record per row, e.g. status tables and fee schedules).
"""

from typing import Any

from rag.parsing.models import Block
from rag.parsing.tables import STATE_HEADERS

NO_HEADERS = "table_row_no_headers"


def _pair(label: str, value: str) -> str:
    return f"[{label} | {value}]"


def _columns_row(meta: dict[str, Any]) -> tuple[str, bool]:
    column = str(meta.get("column") or "").strip()
    title = str(meta.get("table_title") or "").strip()
    item = str(meta.get("item") or "").strip()
    if not column:
        return item, False
    is_state = column.lower() in STATE_HEADERS
    parts: list[str] = []
    if title:
        parts.append(_pair("Category" if is_state else "Table", title))
    parts.append(_pair("Status" if is_state else "Column", column))
    return " ".join([*parts, item]), True


def _rows_row(meta: dict[str, Any]) -> tuple[str, bool]:
    raw_header = list(meta.get("header") or [])
    by_header = meta.get("cells") or {}
    key = str(meta.get("row_key") or "").strip()
    parts: list[str] = []
    labelled = False
    for index, raw in enumerate(raw_header):
        name, value = str(raw).strip(), str(by_header.get(raw, "")).strip()
        if index == 0:
            value = value or key
        if not value:
            continue
        if name:
            labelled = True
            parts.append(_pair(name, value))
        elif index == 0 and meta.get("category"):  # fee rows: the first column is the category
            parts.append(_pair("Category", value))
        else:
            parts.append(value)  # under an unnamed column: kept, but not labelled
    if meta.get("rate_type"):
        parts.append(_pair("Rate type", str(meta["rate_type"])))
    return " ".join(parts), labelled


def render_table_row(block: Block) -> tuple[str, bool]:
    """(text, has_headers) for one `table_row` block.

    `has_headers` is False when the parser gave no column labels to render, so the caller can
    flag the row (it is still emitted, as the parser's own text, so nothing is lost).
    """
    meta = block.meta
    build = _columns_row if meta.get("mode") == "columns" else _rows_row
    text, ok = build(meta)
    if not ok or not text.strip():
        return block.text.strip(), False
    return text.strip(), True
