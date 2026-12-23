"""Reading order for lists that are laid out in visual columns.

Chrome prints some bullet lists in two side-by-side columns (e.g. the prohibited-category
index). Sorting lines by y alone interleaves the columns and makes right-column items look
like children of left-column items. We detect such runs from the *bullet dots* (two clusters
far apart horizontally, filled or hollow: a page may hold only the hollow children of the
right column) and read the left column completely before the right one.

A column list that hits the page bottom and picks up again at the top of the next page is one
list: its left column is read through *both* pages before its right column, otherwise the
children of a right-column parent would land after the next page's left column.
"""

from dataclasses import dataclass

from rag.parsing.layout import Line, PageLayout, Rect, cluster_values

COLUMN_MIN_GAP = 120.0  # min horizontal distance between two bullet columns
BULLET_X_TOL = 6.0
FLOW_INDENT = 6.0  # text indented further than this from the flow edge belongs to a list
BOX_PAD = 2.0
# A run reaching within this distance of the page bottom may continue at the next page's top.
CONTINUE_ZONE = 90.0
CONTINUE_BOUND_TOL = 30.0  # column boundaries of a continued run may drift this much

# (anchor page, anchor top, column): sorts all lines of one (possibly multi-page) list run
# together, left column first.
ColumnKey = tuple[int, float, int]


@dataclass
class ColumnRun:
    """Consecutive list lines on one page that sit in two or more visual columns."""

    lines: list[Line]
    bounds: list[float]  # x positions separating the columns
    columns: dict[Line, int]

    @property
    def top(self) -> float:
        return min(ln.y0 for ln in self.lines)

    @property
    def bottom(self) -> float:
        return max(ln.y1 for ln in self.lines)


def column_runs(lines: list[Line], boxes: list[Rect]) -> list[ColumnRun]:
    """The multi-column list runs of one page, top to bottom."""
    xs = cluster_values([ln.bullet.x for ln in lines if ln.bullet], BULLET_X_TOL)
    bounds = [(a + b) / 2 for a, b in zip(xs, xs[1:], strict=False) if b - a >= COLUMN_MIN_GAP]
    flow = [ln.x0 for ln in lines if not ln.bullet]
    if not bounds or not flow:
        return []
    flow_left = min(flow)

    def column(ln: Line) -> int:
        x = ln.bullet.x if ln.bullet else ln.x0
        return sum(1 for b in bounds if x >= b)

    def in_list(ln: Line) -> bool:
        boxed = any(b.contains(ln.cx, ln.cy, BOX_PAD) for b in boxes)
        return not boxed and (ln.bullet is not None or ln.x0 > flow_left + FLOW_INDENT)

    runs: list[ColumnRun] = []
    current: list[Line] = []

    def close() -> None:
        if len({column(ln) for ln in current if ln.bullet}) >= 2:
            runs.append(ColumnRun(list(current), bounds, {ln: column(ln) for ln in current}))
        current.clear()

    for ln in sorted(lines, key=lambda ln: (ln.y0, ln.x0)):
        if in_list(ln):
            current.append(ln)
        else:
            close()
    close()
    return runs


def _continues(prev: ColumnRun, prev_page: PageLayout, run: ColumnRun) -> bool:
    drift = (abs(a - b) for a, b in zip(prev.bounds, run.bounds, strict=True))
    return (
        prev.bottom >= prev_page.height - CONTINUE_ZONE
        and run.top <= CONTINUE_ZONE
        and len(prev.bounds) == len(run.bounds)
        and all(d <= CONTINUE_BOUND_TOL for d in drift)
    )


def column_keys(pages: list[tuple[PageLayout, list[Line]]]) -> dict[Line, ColumnKey]:
    """Map each line in a multi-column list run to its `ColumnKey`.

    `pages` are consecutive (layout, non-table lines) pairs. Lines not in such a run are
    absent; callers fall back to plain (page, y, x) ordering.
    """
    keys: dict[Line, ColumnKey] = {}
    # last run of the previous page: it alone can continue onto this page
    carried: tuple[ColumnRun, PageLayout, ColumnKey] | None = None
    for layout, lines in pages:
        last: tuple[ColumnRun, PageLayout, ColumnKey] | None = None
        for run in column_runs(lines, layout.boxes):
            anchor = (layout.number, run.top)
            if carried is not None and _continues(carried[0], carried[1], run):
                anchor = carried[2][:2]
            keys.update({ln: (*anchor, col) for ln, col in run.columns.items()})
            last = (run, layout, (*anchor, 0))
        carried = last
    return keys
