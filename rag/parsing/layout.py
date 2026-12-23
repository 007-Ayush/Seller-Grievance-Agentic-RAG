"""Geometry extraction: turn a PyMuPDF page into plain lines, rule rects, bullet dots and boxes.

Why a custom layer instead of `page.get_text()`: Chrome "print to PDF" captures of a web page
keep *no* semantic structure. Everything we need (table borders, bullets, call-out boxes) is
only present as vector drawings and image rects, so we harvest those once, here, and let the
cleaner / table / block stages work on simple Python objects (testable without any PDF).
"""

import re
from dataclasses import dataclass, field

import pymupdf

# Chrome draws table borders as hair-thin *filled* rects in a light gray, not as strokes,
# which is why `page.find_tables()` alone misses them.
RULE_MAX_THICKNESS = 1.6
RULE_MIN_LENGTH = 8.0
RULE_GRAY_RANGE = (0.80, 0.97)
RULE_GRAY_SPREAD = 0.05

# Bullets are tiny circles: filled for level 1, hollow (stroked) for nested levels.
DOT_MIN, DOT_MAX = 1.5, 7.0
DOT_MAX_LUMINANCE = 0.45
# Max horizontal gap between a bullet dot and the first glyph of its text.
DOT_TEXT_GAP = 14.0

# Call-out boxes are background images at least this wide and this tall.
BOX_MIN_WIDTH = 250.0
BOX_MIN_HEIGHT = 12.0
RIGHT_MARGIN_TOL = 1.0
JUSTIFY_MAX_GAP = 1.6  # in font sizes

_SPACES = re.compile(r"\s+")
_GLYPH_BULLETS = frozenset({"•", "o", "○", "▪", "●", "◦", "·", "-", "–", "■", "□"})


@dataclass(frozen=True, slots=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
        return self.x0 - pad <= x <= self.x1 + pad and self.y0 - pad <= y <= self.y1 + pad


@dataclass(frozen=True, slots=True)
class Bullet:
    """A bullet dot attached to a text line. `x` is the dot's left edge."""

    x: float
    filled: bool


@dataclass(slots=True, eq=False)
class Line:
    """One visual text line. Identity-hashed so lines can live in sets."""

    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    bold: bool  # every visible span is bold
    lead_bold: bool  # the first span is bold (bold lead-in such as "Notes: ...")
    bullet: Bullet | None = None
    # fragments this line was fused from (justified-line repair); lets table code split it
    # again when the fragments turn out to belong to different columns
    parts: tuple["Line", ...] = ()

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class PageLayout:
    number: int  # 1-based
    width: float
    height: float
    lines: list[Line] = field(default_factory=list)
    boxes: list[Rect] = field(default_factory=list)
    v_rules: list[Rect] = field(default_factory=list)
    h_rules: list[Rect] = field(default_factory=list)
    dots: list[tuple[Rect, bool]] = field(default_factory=list)
    native: pymupdf.Page | None = None  # kept only for the `find_tables()` fallback


def normalise_text(text: str) -> str:
    return _SPACES.sub(" ", text.replace("\xa0", " ")).strip()


def join_lines(texts: list[str]) -> str:
    """Join wrapped lines into one string; a trailing hyphen + lowercase glues the word."""
    out = ""
    for text in texts:
        if not out:
            out = text
        elif out.endswith("-") and text[:1].islower():
            out += text
        else:
            out += " " + text
    return out


def cluster_values(values: list[float], tol: float) -> list[float]:
    """Sorted values with neighbours closer than `tol` merged into their running mean."""
    out: list[float] = []
    for v in sorted(values):
        if out and v - out[-1] <= tol:
            out[-1] = (out[-1] + v) / 2
        else:
            out.append(v)
    return out


def _is_bold(span: dict) -> bool:
    return bool(span["flags"] & 16) or "bold" in span["font"].lower()


def _make_line(raw: dict, page: int) -> Line | None:
    spans = [s for s in raw["spans"] if s["text"].strip()]
    if not spans:
        return None
    x0, y0, x1, y1 = raw["bbox"]
    return Line(
        page=page,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        text=normalise_text("".join(s["text"] for s in raw["spans"])),
        size=round(spans[0]["size"], 2),
        bold=all(_is_bold(s) for s in spans),
        lead_bold=_is_bold(spans[0]),
    )


def _rgb(color: object) -> tuple[float, float, float] | None:
    if isinstance(color, tuple | list) and len(color) == 3:
        return float(color[0]), float(color[1]), float(color[2])
    return None


def _is_light_gray(rgb: tuple[float, float, float]) -> bool:
    low, high = RULE_GRAY_RANGE
    return all(low <= c <= high for c in rgb) and max(rgb) - min(rgb) <= RULE_GRAY_SPREAD


def _luminance(rgb: tuple[float, float, float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _classify_drawing(layout: PageLayout, drawing: dict) -> None:
    fill = _rgb(drawing.get("fill"))
    rgb = fill or _rgb(drawing.get("color"))
    if rgb is None:
        return
    r = drawing["rect"]
    rect = Rect(r.x0, r.y0, r.x1, r.y1)
    thin = min(rect.width, rect.height) <= RULE_MAX_THICKNESS
    long_enough = max(rect.width, rect.height) >= RULE_MIN_LENGTH
    if thin and long_enough and _is_light_gray(rgb):
        (layout.v_rules if rect.height > rect.width else layout.h_rules).append(rect)
    elif DOT_MIN <= rect.width <= DOT_MAX and DOT_MIN <= rect.height <= DOT_MAX:
        if _luminance(rgb) < DOT_MAX_LUMINANCE:
            layout.dots.append((rect, fill is not None))


def extract_page(page: pymupdf.Page, number: int) -> PageLayout:
    """Read one page into a `PageLayout` (text lines + the vector furniture around them)."""
    layout = PageLayout(number, page.rect.width, page.rect.height, native=page)
    for block in page.get_text("dict")["blocks"]:
        if block["type"] == 1:
            rect = Rect(*block["bbox"])
            if rect.width >= BOX_MIN_WIDTH and rect.height >= BOX_MIN_HEIGHT:
                layout.boxes.append(rect)
            continue
        for raw in block["lines"]:
            line = _make_line(raw, number)
            if line:
                layout.lines.append(line)
    layout.boxes = list(dict.fromkeys(layout.boxes))
    layout.lines = merge_justified(layout.lines)
    for drawing in page.get_drawings():
        _classify_drawing(layout, drawing)
    return layout


def merge_justified(lines: list[Line]) -> list[Line]:
    """Re-join the fragments PyMuPDF makes of a justified line.

    Wide justified word gaps make PyMuPDF emit several "lines" on one baseline. We merge
    same-baseline neighbours only when the run ends on a right margin shared by 3+ other
    lines (that is what a justified line looks like). Borderless table columns end at ragged
    x positions, so they are never merged by accident.
    """
    ends = [ln.x1 for ln in lines]
    margins = [x for x in ends if sum(1 for y in ends if abs(x - y) <= RIGHT_MARGIN_TOL) >= 4]

    def justified_end(x: float) -> bool:
        return any(abs(x - m) <= RIGHT_MARGIN_TOL for m in margins)

    out: list[Line] = []
    run: list[Line] = []

    def close() -> None:
        if len(run) > 1 and justified_end(run[-1].x1):
            out.append(fuse_lines(run))
        else:
            out.extend(run)
        run.clear()

    for ln in sorted(lines, key=lambda ln: (round(ln.cy), ln.x0)):
        if run and not _same_baseline_neighbour(run[-1], ln):
            close()
        run.append(ln)
    close()
    return out


def _same_baseline_neighbour(a: Line, b: Line) -> bool:
    glyph = a.text in _GLYPH_BULLETS or b.text in _GLYPH_BULLETS
    return (
        not glyph
        and abs(a.cy - b.cy) <= 0.2 * a.size
        and abs(a.size - b.size) <= 0.3
        and 0 < b.x0 - a.x1 <= JUSTIFY_MAX_GAP * a.size
    )


def fuse_lines(parts: list[Line]) -> Line:
    """One line made of same-baseline fragments (remembered in `parts`)."""
    first = parts[0]
    return Line(
        first.page,
        first.x0,
        min(p.y0 for p in parts),
        max(p.x1 for p in parts),
        max(p.y1 for p in parts),
        " ".join(p.text for p in parts),
        first.size,
        all(p.bold for p in parts),
        first.lead_bold,
        parts=tuple(parts),
    )


def attach_bullets(lines: list[Line], dots: list[tuple[Rect, bool]]) -> None:
    """Mark the first line of every list item with the dot drawn just left of it.

    Wrapped continuation lines carry no dot, so "has a dot" == "starts a new item".
    """
    for rect, filled in dots:
        best: Line | None = None
        best_dy = 1e9
        for line in lines:
            gap = line.x0 - rect.x1
            if line.bullet is not None or not -1.0 <= gap <= DOT_TEXT_GAP:
                continue
            dy = abs(line.cy - rect.cy)
            if dy <= max(4.0, 0.45 * line.height) and dy < best_dy:
                best, best_dy = line, dy
        if best is not None:
            best.bullet = Bullet(rect.x0, filled)


def merge_glyph_bullets(lines: list[Line]) -> list[Line]:
    """Fold standalone bullet glyph lines ("•", "o") into the text line they introduce.

    Word-processor PDFs (the Terms of Use) draw bullets as text glyphs, one line each.
    """
    glyphs = [ln for ln in lines if ln.text in _GLYPH_BULLETS and ln.x1 - ln.x0 < 16]
    if not glyphs:
        return lines
    kept = [ln for ln in lines if ln not in glyphs]
    for glyph in glyphs:
        target = min(
            (ln for ln in kept if 0 < ln.x0 - glyph.x1 <= 30 and abs(ln.cy - glyph.cy) <= 9),
            key=lambda ln: abs(ln.cy - glyph.cy),
            default=None,
        )
        if target is not None:
            target.bullet = Bullet(glyph.x0, glyph.text == "•")
    return kept
