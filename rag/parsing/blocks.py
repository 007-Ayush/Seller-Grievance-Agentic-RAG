"""Block assembly: turn cleaned lines and table fragments into structured `Block`s.

Reading order is geometric (page, y, x). A small state machine tracks the heading stack
(for `section_path`), the open paragraph/list item, an open FAQ question and an open
call-out. Call-outs ("Notes:", "Pro tip") are bordered boxes that are drawn as images, so
their extent is known geometrically and a box cut by a page break continues on the next page.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rag.parsing.columns import ColumnKey, column_keys
from rag.parsing.layout import Line, PageLayout, Rect, cluster_values, join_lines
from rag.parsing.models import Block
from rag.parsing.tables import LogicalTable, TableRegion, TableTracker, table_blocks, table_summary

HEADING_MIN_RATIO = 1.4  # bold text this much larger than body text is a heading
HEADING_SIZE_TOL = 1.3  # point sizes closer than this share a heading level
HEADING_MAX_CHARS = 120
NUMBERED_HEADING_MAX_CHARS = 90
PARA_GAP_RATIO = 2.0  # a larger line-to-line distance (in font sizes) starts a paragraph
INDENT_TOL = 3.5
FAQ_QUESTION_INDENT = 6.0
BOX_PAD = 2.0

FAQ_HEADING_RE = re.compile(r"^frequently asked questions\??$", re.I)
NUMBERED_HEADING_RE = re.compile(r"^(?:(\d{1,2})|([A-Z]))\.\s+\S")
NUMBERED_ITEM_RE = re.compile(r"^(?:(\d{1,2}|[a-z])[.)]|\(([a-z0-9]{1,3})\))\s+\S")
CALLOUT_LABELS = frozenset({"notes", "note", "pro tip", "tip", "important", "warning", "example"})
_SENTENCE_END = tuple('.!?:;"”)')


def estimate_body_size(lines: list[Line]) -> float:
    """Most common font size, weighted by text length (body text dominates)."""
    weights: Counter[float] = Counter()
    for ln in lines:
        weights[round(ln.size, 1)] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else 10.0


class HeadingClassifier:
    """Decide whether a line is a heading, and at which level (2 = top section level)."""

    def __init__(self, lines: list[Line], body_size: float) -> None:
        self.body = body_size
        big = [ln.size for ln in lines if self._is_big(ln)]
        self.sizes = sorted(cluster_values(big, HEADING_SIZE_TOL), reverse=True)

    def _is_big(self, ln: Line) -> bool:
        return (
            ln.bold
            and not ln.bullet
            and len(ln.text) <= HEADING_MAX_CHARS
            and ln.size >= HEADING_MIN_RATIO * self.body
        )

    def level(self, ln: Line) -> int | None:
        if not ln.bold or ln.bullet:
            return None
        if self._is_big(ln):
            nearest = min(range(len(self.sizes)), key=lambda i: abs(self.sizes[i] - ln.size))
            return 2 + nearest
        if FAQ_HEADING_RE.match(ln.text):
            return 2
        numbered = NUMBERED_HEADING_RE.match(ln.text)
        if numbered and len(ln.text) <= NUMBERED_HEADING_MAX_CHARS and ln.size >= 0.95 * self.body:
            return 2 if numbered.group(1) else 3
        return None


@dataclass
class PageContent:
    """What the builder needs from one page after cleaning and table extraction."""

    layout: PageLayout
    lines: list[Line]  # content lines that are NOT inside a table
    regions: list[TableRegion] = field(default_factory=list)


@dataclass
class _Unit:
    lines: list[Line]
    bullet: bool = False
    marker: str | None = None
    level: int = 1

    @property
    def text(self) -> str:
        return join_lines([ln.text for ln in self.lines])


@dataclass
class _Buf:
    kind: str  # paragraph | list_item | faq_question | faq_answer
    units: list[_Unit]


@dataclass
class _Faq:
    index: int = 0
    x0: float = 0.0
    question: Block | None = None


class BlockBuilder:
    def __init__(self, body_size: float, headings: HeadingClassifier, rate_types: bool) -> None:
        self.body_size = body_size
        self.headings = headings
        self.rate_types = rate_types
        self.tracker = TableTracker()
        self.blocks: list[Block] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self._path: list[tuple[int, str]] = []
        self._buf: _Buf | None = None
        self._last: Line | None = None
        self._faq: _Faq | None = None
        self._box: tuple[int, Rect] | None = None
        self._box_callout = False
        self._callout: Block | None = None
        self._callout_last: Line | None = None
        self._col_xs: dict[int, list[float]] = {}  # visual column -> bullet x positions seen
        self._page_firsts: dict[int, Line] = {}
        self._columns: dict[Line, ColumnKey] = {}
        self._column = 0

    # ---- public -------------------------------------------------------------------
    def process(self, pages: list[PageContent]) -> None:
        """Feed the whole document, in reading order (multi-column lists may span pages)."""
        for page in pages:
            first = min(page.lines, key=lambda ln: (ln.y0, ln.x0), default=None)
            if first is not None:
                self._page_firsts[page.layout.number] = first
        self._columns = column_keys([(page.layout, page.lines) for page in pages])
        # Sort key: plain lines order by (page, y, x); lines of a column run share the run's
        # anchor and read column by column, then page by page, then top to bottom.
        keyed: list[tuple[tuple[float, ...], Line | TableRegion, PageLayout]] = []
        for page in pages:
            number = page.layout.number
            for ln in page.lines:
                anchor = self._columns.get(ln, (number, ln.y0, 0))
                keyed.append(((*anchor, number, ln.y0, ln.x0), ln, page.layout))
            for region in page.regions:
                top, left = region.grid.top, region.grid.x_edges[0]
                keyed.append(((number, top, 0, number, top, left), region, page.layout))
        for _, item, layout in sorted(keyed, key=lambda entry: entry[0]):
            if isinstance(item, TableRegion):
                self._table(item)
            else:
                self._line(item, layout)

    def finish(self) -> tuple[list[Block], list[dict[str, Any]]]:
        self._flush()
        self._settle_question()
        out: list[Block] = []
        summaries: list[dict[str, Any]] = []
        for block in self.blocks:
            table_id = block.meta.get("placeholder")
            if table_id is None:
                out.append(block)
                continue
            table: LogicalTable = self.tracker.tables[table_id]
            rows, warns, notes = table_blocks(table, self.rate_types)
            self.warnings.extend(warns)
            self.infos.extend(notes)
            summaries.append(table_summary(table, rows))
            out.extend(rows)
        return out, summaries

    # ---- state helpers ------------------------------------------------------------
    def _section(self) -> list[str]:
        return [title for _, title in self._path]

    def _push_heading(self, level: int, text: str, page: int) -> None:
        while self._path and self._path[-1][0] >= level:
            self._path.pop()
        self._path.append((level, text))
        self.blocks.append(Block("heading", text, self._section(), page, page, {"level": level}))

    def _is_page_first(self, ln: Line) -> bool:
        first = self._page_firsts.get(ln.page)
        return first is not None and ln.y0 <= first.y0 + 3

    def _settle_question(self) -> None:
        """Flag the open FAQ question as unanswered if no answer block followed it."""
        faq = self._faq
        if faq and faq.question and "empty_answer" not in faq.question.meta:
            faq.question.meta["empty_answer"] = True
            self.warnings.append(f"empty FAQ answer: {faq.question.text[:70]}")

    # ---- elements -----------------------------------------------------------------
    def _table(self, region: TableRegion) -> None:
        self._flush()
        self._box = None
        known = len(self.tracker.tables)
        table_id = self.tracker.add(region, self._section())
        if len(self.tracker.tables) > known:
            placeholder = Block(
                "table_row",
                "",
                self._section(),
                region.page,
                region.page,
                {"placeholder": table_id},
            )
            self.blocks.append(placeholder)

    def _line(self, ln: Line, layout: PageLayout) -> None:
        box = next((b for b in layout.boxes if b.contains(ln.cx, ln.cy, BOX_PAD)), None)
        if box is not None:
            self._box_line(ln, box)
            return
        self._box = None
        column = self._columns[ln][2] if ln in self._columns else 0
        if column != self._column:  # switched visual column: each column keeps its own nesting
            self._flush()
            self._column = column
        level = self.headings.level(ln)
        if level is not None:
            self._heading_line(ln, level)
        elif self._faq and self._faq_question_line(ln):
            return
        else:
            self._body_line(ln)

    def _heading_line(self, ln: Line, level: int) -> None:
        self._flush()
        self._settle_question()
        last = self.blocks[-1] if self.blocks else None
        wrapped = (
            self._last is not None
            and last is not None
            and last.kind == "heading"
            and last.meta["level"] == level
            and self._last.page == ln.page
            and ln.y0 - self._last.y1 <= 0.6 * ln.size
            and abs(ln.size - self._last.size) <= 0.3
        )
        if wrapped:
            assert last is not None
            last.text = join_lines([last.text, ln.text])
            self._path[-1] = (level, last.text)
            last.section_path = self._section()
        else:
            self._push_heading(level, ln.text, ln.page)
        self._faq = _Faq(x0=ln.x0) if FAQ_HEADING_RE.match(ln.text) else None
        self._last = ln
        self._col_xs.clear()

    # ---- call-out boxes -----------------------------------------------------------
    def _box_line(self, ln: Line, box: Rect) -> None:
        if self._box != (ln.page, box):
            self._flush()
            self._box = (ln.page, box)
            if self._start_box(ln):
                return
        if self._box_callout:
            self._callout_append(ln)
        else:
            self._body_line(ln)

    @staticmethod
    def _callout_label(ln: Line) -> str | None:
        key = ln.text.lower().rstrip(":").strip()
        return ln.text.rstrip(":").strip() if ln.bold and key in CALLOUT_LABELS else None

    def _start_box(self, first: Line) -> bool:
        """Classify a freshly met box; True if its first line was only a label (consumed)."""
        if first.bold and first.text.lower().rstrip(":").strip() == "overview":
            self._settle_question()
            self._push_heading(2, "Overview", first.page)
            self._box_callout = False
            self._faq, self._last = None, first
            return True
        label = self._callout_label(first)
        continuing = (
            label is None
            and self._callout is not None
            and bool(self.blocks)
            and self.blocks[-1] is self._callout
            and self._is_page_first(first)
        )
        self._box_callout = label is not None or continuing
        if label is None:
            return False
        block = Block("callout", "", self._section(), first.page, first.page, {"label": label})
        self.blocks.append(block)
        self._callout, self._callout_last = block, None
        return True

    def _callout_append(self, ln: Line) -> None:
        block, prev = self._callout, self._callout_last
        assert block is not None
        new_para = (
            prev is not None and prev.page == ln.page and ln.y0 - prev.y0 > PARA_GAP_RATIO * ln.size
        )
        if not block.text:
            block.text = ln.text
        elif new_para:
            block.text += "\n" + ln.text
        else:
            block.text = join_lines([block.text, ln.text])
        block.page_end = ln.page
        self._callout_last = ln
        self._last = ln

    # ---- FAQ ----------------------------------------------------------------------
    def _faq_question_line(self, ln: Line) -> bool:
        faq = self._faq
        assert faq is not None
        if not ln.bold or ln.x0 < faq.x0 + FAQ_QUESTION_INDENT:
            return False
        buf = self._buf
        if buf and buf.kind == "faq_question" and abs(ln.x0 - buf.units[0].lines[0].x0) <= 2:
            buf.units[0].lines.append(ln)  # wrapped question
        else:
            self._flush()
            self._settle_question()
            self._buf = _Buf("faq_question", [_Unit([ln])])
        self._last = ln
        return True

    # ---- body text ----------------------------------------------------------------
    def _starts_unit(self, ln: Line) -> bool:
        buf, prev = self._buf, self._last
        if buf is None or prev is None:
            return True
        if ln.bullet or NUMBERED_ITEM_RE.match(ln.text):
            return True
        if ln.lead_bold and not prev.lead_bold:
            return True
        first = buf.units[-1].lines[0]
        hanging = first.bullet is not None and abs(ln.x0 - first.bullet.x) <= INDENT_TOL
        if abs(ln.x0 - first.x0) > INDENT_TOL and not hanging:
            return True
        if prev.page == ln.page:
            return ln.y0 - prev.y0 > PARA_GAP_RATIO * ln.size
        ended = prev.text.endswith(_SENTENCE_END)
        return not (self._is_page_first(ln) and (not ended or ln.text[:1].islower()))

    def _body_line(self, ln: Line) -> None:
        start = self._starts_unit(ln)
        in_answer = self._in_faq_answer()
        listy = bool(ln.bullet or NUMBERED_ITEM_RE.match(ln.text))
        buf = self._buf
        wraps_item = buf is not None and buf.kind == "list_item" and not start
        if in_answer:
            kind = "faq_answer"
        else:
            kind = "list_item" if listy or wraps_item else "paragraph"
        if buf is not None and buf.kind == kind and not start:
            buf.units[-1].lines.append(ln)
        elif buf is not None and kind == "faq_answer" and buf.kind == "faq_answer":
            buf.units.append(self._new_unit(ln))
        else:
            self._flush()
            if kind != "list_item":
                self._col_xs.clear()
            self._buf = _Buf(kind, [self._new_unit(ln)])
        self._last = ln

    def _in_faq_answer(self) -> bool:
        """Inside a FAQ section and past its first question: plain text is an answer."""
        faq, buf = self._faq, self._buf
        return faq is not None and (
            faq.question is not None or bool(buf and buf.kind == "faq_question")
        )

    def _new_unit(self, ln: Line) -> _Unit:
        numbered = NUMBERED_ITEM_RE.match(ln.text)
        if not (ln.bullet or numbered):
            return _Unit([ln])
        x = ln.bullet.x if ln.bullet else ln.x0
        list_xs = self._col_xs.setdefault(self._column, [])
        level = 1 + sum(1 for known in list_xs if known < x - 3)
        if not any(abs(known - x) <= 3 for known in list_xs):
            list_xs.append(x)
        marker = None
        if numbered and not ln.bullet:
            marker = numbered.group(1) or numbered.group(2)
        return _Unit([ln], bullet=bool(ln.bullet), marker=marker, level=level)

    def _flush(self) -> None:
        buf, self._buf = self._buf, None
        if buf is None:
            return
        first, last = buf.units[0].lines[0], buf.units[-1].lines[-1]
        pages = (first.page, last.page)
        meta: dict[str, Any]
        if buf.kind == "faq_question":
            faq = self._faq
            assert faq is not None
            faq.index += 1
            meta = {"faq_id": faq.index}
            block = Block(buf.kind, buf.units[0].text, self._section(), *pages, meta)
            faq.question = block
            self.blocks.append(block)
        elif buf.kind == "faq_answer":
            faq = self._faq
            assert faq is not None and faq.question is not None
            parts = [("- " if u.bullet else "") + u.text for u in buf.units]
            meta = {"faq_id": faq.index, "question": faq.question.text}
            faq.question.meta["empty_answer"] = False
            self.blocks.append(Block(buf.kind, "\n".join(parts), self._section(), *pages, meta))
        elif buf.kind == "list_item":
            unit = buf.units[0]
            meta = {"level": unit.level, "marker": "bullet" if unit.bullet else "number"}
            if unit.marker:
                meta["number"] = unit.marker
            self.blocks.append(Block(buf.kind, unit.text, self._section(), *pages, meta))
        else:
            self.blocks.append(Block(buf.kind, buf.units[0].text, self._section(), *pages))
