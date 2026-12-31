"""PDF -> `ParsedDocument`: the orchestration layer of the parsing package.

Pipeline: extract geometry -> clean chrome -> attach bullets -> find table grids and assign
cells by position -> build blocks (tables merged across pages) -> resolve metadata/warnings.
"""

import re
from datetime import date
from pathlib import Path

import pymupdf

from rag.constants import REAL
from rag.parsing.blocks import (
    BlockBuilder,
    HeadingClassifier,
    PageContent,
    estimate_body_size,
)
from rag.parsing.clause_refs import annotate_headings
from rag.parsing.cleaner import CHROME_WORDS, CleanedDocument, clean_document, is_chrome_text
from rag.parsing.files import file_sha256
from rag.parsing.grids import assign_cells, find_grids
from rag.parsing.layout import attach_bullets, extract_page, merge_glyph_bullets
from rag.parsing.models import Block, ParsedDocument
from rag.parsing.registry import lookup
from rag.parsing.tables import TableRegion

_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_DATE_RE = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),\s*(\d{4})")
_REV_RE = re.compile(r"\bRev\s?(\d{1,2})\.(\d{1,2})\.(\d{2})\b")
_STAMP_RE = re.compile(r"^last updated:\s*(.+)$", re.I)


def parse_date(text: str) -> str | None:
    """'Dec 9, 2025' / 'June 3, 2024' -> ISO date; None if no date is present."""
    match = _DATE_RE.search(text)
    month = _MONTHS.get(match.group(1)[:3].lower()) if match else None
    if not match or month is None:
        return None
    try:
        return date(int(match.group(3)), month, int(match.group(2))).isoformat()
    except ValueError:
        return None


def parse_revision(text: str) -> tuple[str, str] | None:
    """'Rev6.3.24' (M.D.YY) -> ('Rev6.3.24', '2024-06-03')."""
    match = _REV_RE.search(text)
    if not match:
        return None
    month, day, year = (int(g) for g in match.groups())
    try:
        return match.group(0).replace(" ", ""), date(2000 + year, month, day).isoformat()
    except ValueError:
        return None


def _build_contents(cleaned: CleanedDocument, warnings: list[str]) -> list[PageContent]:
    """Attach bullets, find table grids and move table lines out of the body text."""
    contents: list[PageContent] = []
    for page in cleaned.pages:
        attach_bullets(page.lines, page.dots)
        remaining, regions = page.lines, []
        grids, grid_warnings = find_grids(page, page.lines, cleaned.meta.margin_top)
        warnings.extend(grid_warnings)
        for grid in grids:
            cells, used = assign_cells(grid, remaining)
            if not used:
                continue
            taken = set(used)
            remaining = [ln for ln in remaining if ln not in taken]
            regions.append(TableRegion(grid, cells))
        contents.append(PageContent(page, remaining, regions))
    return contents


def _pop_revision_stamp(blocks: list[Block]) -> str | None:
    """Move a 'Last Updated: <date>' paragraph out of the body into metadata (Terms of Use)."""
    for idx, block in enumerate(blocks):
        match = _STAMP_RE.match(block.text) if block.kind == "paragraph" else None
        if match and parse_date(match.group(1)):
            del blocks[idx]
            return match.group(1)
    return None


def _leftover_chrome(blocks: list[Block]) -> list[str]:
    found: list[str] = []
    for block in blocks:
        for line in block.text.split("\n"):
            hit = is_chrome_text(line) or any(w in line for w in CHROME_WORDS)
            if hit:
                found.append(f"leftover chrome-like text on p{block.page_start}: {line[:60]!r}")
    return found


def _resolve_dates(cleaned: CleanedDocument, blocks: list[Block]) -> tuple[str | None, str | None]:
    """(last_updated ISO, version_label) from the Learn 'Last updated on' line or Terms stamps."""
    last_updated = parse_date(cleaned.meta.last_updated_text or "")
    running = " ".join(cleaned.meta.running_text)
    revision = parse_revision(running) or next(
        (r for _, _, text in cleaned.removed if (r := parse_revision(text))), None
    )
    stamp = _pop_revision_stamp(blocks)
    if last_updated is None and stamp:
        last_updated = parse_date(stamp)
    if last_updated is None and revision:
        last_updated = revision[1]
    version = revision[0] if revision else last_updated
    return last_updated, version


def parse_pdf(path: str | Path) -> ParsedDocument:
    """Parse one PDF into a cleaned, structured document (never raises on odd layouts)."""
    path = Path(path)
    entry, warnings = lookup(path.name)
    with pymupdf.open(path) as pdf:
        layouts = [extract_page(page, i) for i, page in enumerate(pdf, 1)]
        if not layouts:
            raise ValueError(f"{path.name}: PDF has no pages")
        for layout in layouts:
            layout.lines = merge_glyph_bullets(layout.lines)
        cleaned = clean_document(layouts)
        contents = _build_contents(cleaned, warnings)

    body = [ln for c in contents for ln in c.lines]
    size = estimate_body_size([ln for page in cleaned.pages for ln in page.lines] or body)
    builder = BlockBuilder(size, HeadingClassifier(body, size), entry.doc_type == "fee_schedule")
    builder.process(contents)
    blocks, tables = builder.finish()
    warnings.extend(builder.warnings)

    last_updated, version = _resolve_dates(cleaned, blocks)
    title = cleaned.meta.title or entry.title or path.stem
    if cleaned.meta.title is None and entry.title is None:
        warnings.append("no title found; used the filename")
    if last_updated is None:
        warnings.append("no last-updated date found in the PDF")
    doc_id = entry.doc_id(last_updated)
    fixed_date = doc_id.rsplit("__", 1)[-1]
    if not entry.date_from_pdf and last_updated and fixed_date != last_updated:
        warnings.append(f"registry date {fixed_date} differs from PDF date {last_updated}")
    warnings.extend(_leftover_chrome(blocks))
    annotate_headings(blocks)
    return ParsedDocument(
        source_file=path.name,
        title=title,
        doc_type=entry.doc_type,
        doc_id=doc_id,
        last_updated=last_updated,
        version_label=version,
        blocks=blocks,
        warnings=warnings,
        infos=builder.infos,
        page_count=len(layouts),
        date_confirmed=entry.date_confirmed,
        tables=tables,
        source_sha256=file_sha256(path),
        scope=REAL,
        local_only=True,
        doc_family=entry.short_name,
        version=last_updated or "undated",
        effective_date=last_updated,
    )
