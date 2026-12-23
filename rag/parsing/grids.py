"""Table grid detection and cell assignment.

Three strategies, tried in order of reliability for each page:

1. **rules**  - Chrome draws table borders as hair-thin gray rects (see `layout.py`). Vertical
   rules give the column edges, horizontal rules give the row edges. This is exact and is what
   rescues the tri-state tables, where `find_tables()` finds nothing.
2. **native** - `page.find_tables()` for PDFs that do stroke real lines.
3. **header** - borderless tables: cluster words by x-position using the bold header row.

Cells are assigned by *position*, never by reading order: linear text order silently puts
"Firearm cleaning kits" into the wrong column of a tri-state table.
"""

from dataclasses import dataclass, field
from typing import NamedTuple

from rag.parsing.layout import Line, PageLayout, Rect, cluster_values, fuse_lines

Y_CLUSTER = 2.0
X_CLUSTER = 3.0
MIN_VRULE_LENGTH = 8.0
# A horizontal rule is a row separator only if it spans most of the table width.
MIN_ROW_RULE_SHARE = 0.6
HEADER_MAX_CHARS = 45
HEADER_MIN_GAP = 18.0
FALLBACK_PAD = 4.0
MIN_FALLBACK_BODY_LINES = 2
FALLBACK_MAX_GAP_LINES = 2.5
# Tolerance when deciding that a rule touches the top margin / the page edge.
EDGE_SLACK = 6.0
# A cut table's stub rule starts within this distance of the page bottom.
STUB_ZONE = 60.0


class _VSeg(NamedTuple):
    """A vertical rule: clipped extent (y0, y1) and raw extent (raw0, raw1) before clipping."""

    x: float
    y0: float
    y1: float
    raw0: float
    raw1: float


@dataclass
class Grid:
    """Column/row geometry of one table fragment on one page."""

    page: int
    x_edges: list[float]  # n_cols + 1 boundaries, left to right
    top: float
    bottom: float
    row_edges: list[float] = field(default_factory=list)  # interior horizontal rules
    source: str = "rules"
    reaches_top: bool = False  # clipped at the top margin -> may continue from last page
    reaches_bottom: bool = False  # clipped at the bottom margin -> may continue next page

    @property
    def n_cols(self) -> int:
        return max(len(self.x_edges) - 1, 0)

    @property
    def band_edges(self) -> list[float]:
        return [self.top, *self.row_edges, self.bottom]

    @property
    def n_bands(self) -> int:
        return len(self.band_edges) - 1

    def contains(self, line: Line) -> bool:
        return (
            self.x_edges[0] - 2 <= line.cx <= self.x_edges[-1] + 2
            and self.top - 1 <= line.cy <= self.bottom + 1
        )

    def column_of(self, line: Line) -> int:
        """The column a line overlaps most (by width), so a line that starts a hair left of
        its column edge, or ends past it, still lands in the column that holds its text."""
        spans = zip(self.x_edges, self.x_edges[1:], strict=False)
        overlaps = [min(line.x1, hi) - max(line.x0, lo) for lo, hi in spans]
        return max(range(len(overlaps)), key=lambda col: (overlaps[col], -col))

    def cell_of(self, line: Line) -> tuple[int, int]:
        band = sum(1 for e in self.band_edges[1:-1] if line.cy >= e)
        return band, self.column_of(line)

    def pieces(self, line: Line) -> list[Line]:
        """Split a fused justified line whose fragments belong to different columns.

        `merge_justified` glues same-baseline fragments together without knowing about the
        table; a wrapped last word of one cell ("... 2% or / below.") can sit next to the
        first line of the neighbouring cell and be fused with it. Fragments are regrouped by
        column here; an ordinary line comes back unchanged.
        """
        if len({self.column_of(p) for p in line.parts}) < 2:
            return [line]
        groups: list[list[Line]] = []
        for part in line.parts:
            if groups and self.column_of(groups[-1][-1]) == self.column_of(part):
                groups[-1].append(part)
            else:
                groups.append([part])
        pieces = [fuse_lines(g) if len(g) > 1 else g[0] for g in groups]
        if line.bullet is not None:  # the dot was attached to the fused line's first word
            pieces[0].bullet = line.bullet
        return pieces


def _segments(layout: PageLayout, top: float) -> list[_VSeg]:
    """Vertical rules clipped to the page content area (below the top margin)."""
    segs = []
    for r in layout.v_rules:
        y0, y1 = max(r.y0, top), min(r.y1, layout.height)
        if y1 - y0 >= MIN_VRULE_LENGTH:
            segs.append(_VSeg(r.cx, y0, y1, r.y0, r.y1))
    return segs


def _components(segs: list[_VSeg], page_height: float) -> list[list[_VSeg]]:
    """Group vertical rules that touch vertically into one table each.

    Chrome also draws a short stub that spills over the page edge where a table is cut by a
    page break; it starts in the bottom margin, in the same column as the table's rules, so it
    is joined to the table above it (this is what tells us the table continues next page).
    """
    comps: list[list[_VSeg]] = []
    bottom = -1e9
    for seg in sorted(segs, key=lambda s: s.y0):
        is_stub = (
            seg.raw1 >= page_height - EDGE_SLACK
            and seg.y0 >= page_height - STUB_ZONE
            and bool(comps)
            and any(abs(seg.x - s.x) <= X_CLUSTER for s in comps[-1])
        )
        if comps and (seg.y0 - bottom <= Y_CLUSTER or is_stub):
            comps[-1].append(seg)
            bottom = max(bottom, seg.y1)
        else:
            comps.append([seg])
            bottom = seg.y1
    return comps


def _row_edges(h_rules: list[Rect], left: float, right: float) -> list[float]:
    by_y: dict[float, float] = {}
    for r in h_rules:
        y = round(r.cy / Y_CLUSTER) * Y_CLUSTER
        by_y[y] = by_y.get(y, 0.0) + r.width
    width = right - left
    return [y for y, covered in sorted(by_y.items()) if covered >= MIN_ROW_RULE_SHARE * width]


def grids_from_rules(layout: PageLayout, top: float) -> list[Grid]:
    """Tables from Chrome's gray rule rects.

    A rule that runs past the page edge (raw y1 >= page height) means the table continues on
    the next page; one that starts at the top margin may be a continuation of the last page.
    """
    grids: list[Grid] = []
    for comp in _components(_segments(layout, top), layout.height):
        c_top, c_bottom = min(s.y0 for s in comp), max(s.y1 for s in comp)
        xs = cluster_values([s.x for s in comp], X_CLUSTER)
        # Chrome draws one rule segment per cell, so keep every segment that touches the
        # span between the first and last vertical rule, not only those covering all of it.
        horiz = [
            r
            for r in layout.h_rules
            if c_top - 1 <= r.cy <= c_bottom + 1 and r.x1 >= xs[0] - 1 and r.x0 <= xs[-1] + 1
        ]
        if not horiz:
            continue
        left, right = min(r.x0 for r in horiz), max(r.x1 for r in horiz)
        edges = [y for y in _row_edges(horiz, left, right) if c_top + 1 < y < c_bottom - 1]
        grids.append(
            Grid(
                page=layout.number,
                x_edges=[left, *xs, right],
                top=c_top,
                bottom=c_bottom,
                row_edges=edges,
                source="rules",
                reaches_top=min(s.raw0 for s in comp) <= top + EDGE_SLACK,
                reaches_bottom=max(s.raw1 for s in comp) >= layout.height - EDGE_SLACK,
            )
        )
    return grids


def _has_empty_column(grid: Grid, lines: list[Line]) -> bool:
    """A real table never has a column with no text; find_tables() sometimes invents one.

    It happily frames a page-wide region around a (removed) sidebar, which shows up as an
    entirely empty column once the chrome is gone.
    """
    cells, _ = assign_cells(grid, lines)
    return any(not any(band[col] for band in cells) for col in range(grid.n_cols))


def grids_from_native(layout: PageLayout, top: float, lines: list[Line]) -> list[Grid]:
    """PyMuPDF's own detector, for PDFs whose borders are real stroked lines."""
    if layout.native is None:
        return []
    grids: list[Grid] = []
    for table in layout.native.find_tables().tables:
        xs = cluster_values([c[0] for c in table.cells] + [c[2] for c in table.cells], X_CLUSTER)
        ys = cluster_values([c[1] for c in table.cells] + [c[3] for c in table.cells], Y_CLUSTER)
        if len(xs) < 3 or len(ys) < 3:  # need >= 2 columns and >= 2 rows
            continue
        grid = Grid(
            layout.number,
            xs,
            ys[0],
            ys[-1],
            ys[1:-1],
            "native",
            ys[0] <= top + EDGE_SLACK,
            ys[-1] >= layout.height - EDGE_SLACK,
        )
        if not _has_empty_column(grid, lines):
            grids.append(grid)
    return grids


def _header_row(lines: list[Line]) -> list[Line] | None:
    """Two or more short bold lines on one visual row, clearly separated horizontally."""
    bold = [ln for ln in lines if ln.bold and len(ln.text) <= HEADER_MAX_CHARS and not ln.bullet]
    for anchor in sorted(bold, key=lambda ln: ln.y0):
        row = sorted((ln for ln in bold if abs(ln.cy - anchor.cy) <= 3), key=lambda ln: ln.x0)
        gaps_ok = all(b.x0 - a.x1 >= HEADER_MIN_GAP for a, b in zip(row, row[1:], strict=False))
        if len(row) >= 2 and gaps_ok:
            return row
    return None


def grid_from_header(layout: PageLayout, lines: list[Line]) -> Grid | None:
    """Borderless fallback: one column per bold header cell, split at the gaps between them.

    Body lines under the header belong to the table until one straddles two columns (prose)
    or a large vertical gap appears. Without row rules the body is a single band, so the table
    is later rendered per column (which is exactly right for tri-state list tables).
    """
    header = _header_row(lines)
    if header is None:
        return None
    y_header = max(h.y1 for h in header)
    body = [ln for ln in lines if ln.y0 >= y_header - 1 and ln not in header]
    starts = [h.x0 for h in header]
    in_table: list[Line] = []
    prev_bottom = y_header
    for ln in sorted(body, key=lambda ln: (ln.y0, ln.x0)):
        straddles = sum(1 for s in starts if ln.x0 < s - 2 < ln.x1) > 1
        if straddles or ln.y0 - prev_bottom > FALLBACK_MAX_GAP_LINES * ln.height:
            break
        in_table.append(ln)
        prev_bottom = max(prev_bottom, ln.y1)
    if len(in_table) < MIN_FALLBACK_BODY_LINES:
        return None
    edges = [min(h.x0 for h in header) - FALLBACK_PAD]
    edges += [(a.x1 + b.x0) / 2 for a, b in zip(header, header[1:], strict=False)]
    edges.append(max(ln.x1 for ln in [*header, *in_table]) + FALLBACK_PAD)
    top = min(h.y0 for h in header) - 1
    last = max(ln.y1 for ln in in_table) + 1
    return Grid(layout.number, edges, top, last, [y_header + 0.5], "header")


def find_grids(layout: PageLayout, lines: list[Line], top: float) -> tuple[list[Grid], list[str]]:
    """Best table geometry for one page, plus warnings about anything suspicious."""
    warnings: list[str] = []
    grids = grids_from_rules(layout, top)
    if not grids:
        grids = grids_from_native(layout, top, lines)
    if not grids:
        fallback = grid_from_header(layout, lines)
        grids = [fallback] if fallback else []
    for grid in grids:
        if grid.n_cols == 0:
            warnings.append(f"page {layout.number}: table with 0 detected columns")
    return [g for g in grids if g.n_cols > 0], warnings


def assign_cells(grid: Grid, lines: list[Line]) -> tuple[list[list[list[Line]]], list[Line]]:
    """Distribute lines into `cells[band][col]` by position; returns (cells, used lines)."""
    cells: list[list[list[Line]]] = [[[] for _ in range(grid.n_cols)] for _ in range(grid.n_bands)]
    used: list[Line] = []
    for ln in sorted(lines, key=lambda ln: (ln.y0, ln.x0)):
        if grid.contains(ln):
            for piece in grid.pieces(ln):
                band, col = grid.cell_of(piece)
                cells[band][col].append(piece)
            used.append(ln)
    return cells, used
