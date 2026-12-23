"""Chrome removal: strip everything that is not document content, *before* tables are built.

The sources are web print-outs, so 25-40% of each page is site furniture. We remove it with
geometry first (left sidebar column, repeated margin header/footer, the sticky nav band) and
fall back to a small explicit string list only where geometry cannot tell chrome from content.
Order matters: chrome sometimes lands *inside* tables, so this runs before table detection.

Everything removed is recorded in `CleanedDocument.removed` so a human can audit the cleaner.
"""

import re
from dataclasses import dataclass, field

from rag.parsing.layout import Line, PageLayout, normalise_text

# Left sidebar of a Learn page: everything whose right edge is left of the content column.
# The content column's left edge is read from the "Last updated" / "In this guide:" line.
CONTENT_ANCHORS = ("last updated on", "reading time", "in this guide")
CONTENT_LEFT_PAD = 2.0

# Margin zones (points) in which a line repeated on most pages is a running header/footer.
TOP_ZONE = 36.0
BOTTOM_ZONE = 56.0
RUNNING_MIN_SHARE = 0.6
RUNNING_MAX_CHARS = 250  # footer URLs are long

# Sticky site header ("Marketplace Learn / Sign In / Home Academy ...") is stamped once per
# document at an arbitrary y. Its text is only chrome *inside* that band.
NAV_BAND_STRINGS = frozenset(
    {"home", "academy", "new", "guides", "events", "forum", "tools", "news", "faq"}
)
NAV_ALWAYS = frozenset({"marketplace learn", "sign in", "search in guides...", "bookmark"})
NAV_BAND_TOP_PAD = 4.0
NAV_BAND_BOTTOM_PAD = 2.0

# Footer cards/links. Normally dropped wholesale by the terminator; kept as a second line of
# defence and for the "leftover chrome" warning in the parser.
FOOTER_STRINGS = frozenset(
    {
        "seller resources",
        "developer portal",
        "seller support",
        "seller better blog",
        "get to know us!",
        "shop walmart.com",
        "walmart inc",
        "@walmartlabs",
        "the walmart digital museum",
        "follow us",
        "privacy policy",
    }
)
FOOTER_RE = re.compile(r"©\s*\d{4}\s+walmart", re.I)

# Everything from one of these (bold) headings onward is cards/footer, never policy text.
TERMINATOR_RE = re.compile(
    r"^(related guides|helpful resources|tell us what you think|more in .+)$", re.I
)

LAST_UPDATED_RE = re.compile(r"^last updated on\b", re.I)
READING_TIME_RE = re.compile(r"^reading time\b", re.I)
IN_THIS_GUIDE_RE = re.compile(r"^in this guide:?$", re.I)
# Video-thumbnail duration badges ("01:52") that leak into the text layer.
STRAY_TIME_RE = re.compile(r"^\d{1,2}:\d{2}$")
GUIDE_LABEL = "Guide"
_DIGITS = re.compile(r"\d+")
TOC_INDENT = 10.0


@dataclass
class ChromeMeta:
    """Facts harvested from the chrome before it is thrown away."""

    title: str | None = None
    last_updated_text: str | None = None
    running_text: list[str] = field(default_factory=list)
    content_left: float = 0.0
    margin_top: float = 0.0


@dataclass
class CleanedDocument:
    pages: list[PageLayout]
    meta: ChromeMeta
    removed: list[tuple[int, str, str]] = field(default_factory=list)  # (page, reason, text)
    terminated_at: tuple[int, float] | None = None


@dataclass
class _PageContext:
    """Per-document facts the line classifier needs."""

    meta: ChromeMeta
    running: set[Line]
    title_lines: set[Line]
    label: Line | None


# Words that must never survive in block text; shared by the parser's leftover warning and the
# quality gate.
CHROME_WORDS = ("Sign In", "Walmart Digital Museum", "Bookmark", "Reading time")


def is_chrome_text(text: str) -> bool:
    """True for a string that is unmistakably site chrome (used for leftover warnings)."""
    norm = normalise_text(text).lower()
    return (
        norm in NAV_ALWAYS
        or norm in FOOTER_STRINGS
        or bool(FOOTER_RE.search(norm) or READING_TIME_RE.match(norm))
    )


def _find_content_left(page: PageLayout) -> float:
    xs = [ln.x0 for ln in page.lines if any(ln.text.lower().startswith(a) for a in CONTENT_ANCHORS)]
    return min(xs) - CONTENT_LEFT_PAD if xs else 0.0


def _find_title(page: PageLayout) -> tuple[str | None, set[Line], Line | None]:
    """Title = the bold line(s) directly under the small 'Guide' label on page 1."""
    label = next((ln for ln in page.lines if ln.text == GUIDE_LABEL and not ln.bold), None)
    if label is None:
        return None, set(), None
    below = sorted(
        (
            ln
            for ln in page.lines
            if ln.bold and ln.y0 >= label.y1 - 1 and abs(ln.x0 - label.x0) <= 4
        ),
        key=lambda ln: ln.y0,
    )
    parts: list[Line] = []
    for ln in below:
        if parts and (abs(ln.size - parts[0].size) > 0.3 or ln.y0 - parts[-1].y1 > 0.8 * ln.size):
            break
        if not parts and ln.y0 - label.y1 > 30:
            break
        parts.append(ln)
    title = normalise_text(" ".join(p.text for p in parts)) or None
    return title, set(parts), label


def _running_lines(pages: list[PageLayout]) -> set[Line]:
    """Lines in the top/bottom margins that repeat (digits ignored) on most pages."""
    if len(pages) < 2:
        return set()
    seen: dict[tuple[str, int], list[Line]] = {}
    for page in pages:
        for ln in page.lines:
            in_zone = ln.y1 <= TOP_ZONE or ln.y0 >= page.height - BOTTOM_ZONE
            if in_zone and len(ln.text) <= RUNNING_MAX_CHARS:
                key = (_DIGITS.sub("#", ln.text), round(ln.y0 / 3))
                seen.setdefault(key, []).append(ln)
    needed = max(2, round(RUNNING_MIN_SHARE * len(pages)))
    return {ln for group in seen.values() if len(group) >= needed for ln in group}


def _nav_band(page: PageLayout) -> tuple[float, float] | None:
    brand = next(
        (ln for ln in page.lines if ln.text.lower() == "marketplace learn" and ln.x0 < 130),
        None,
    )
    if brand is None:
        return None
    home = next((ln for ln in page.lines if ln.text == "Home" and ln.y0 > brand.y0), None)
    bottom = (home.y1 if home else brand.y1 + 40) + NAV_BAND_BOTTOM_PAD
    return brand.y0 - NAV_BAND_TOP_PAD, bottom


def _drop_toc(kept: list[Line]) -> set[Line]:
    """The 'In this guide:' label plus its run of same-column, same-size entries.

    The first entry shares the label's baseline in the landscape layout, so entries are
    looked up by position rather than "the lines after the label".
    """
    ordered = sorted(kept, key=lambda ln: (ln.cy, ln.x0))
    dropped: set[Line] = set()
    for label in (ln for ln in ordered if IN_THIS_GUIDE_RE.match(ln.text)):
        dropped.add(label)
        entries = [
            ln
            for ln in ordered
            if not ln.bold and ln.cy >= label.cy - 10 and ln.x0 > label.x0 + TOC_INDENT
        ]
        for ln in entries:
            if abs(ln.x0 - entries[0].x0) > 2 or abs(ln.size - entries[0].size) > 0.3:
                break
            dropped.add(ln)
    return dropped


def _line_reason(
    ln: Line, page: PageLayout, ctx: _PageContext, band: tuple[float, float] | None
) -> str | None:
    norm = ln.text.lower()
    if ln in ctx.running:
        return "running-header"
    if ctx.meta.content_left and ln.x1 <= ctx.meta.content_left:
        return "sidebar"
    if ln in ctx.title_lines or ln is ctx.label:
        return "title"
    if page.number == 1 and ctx.label is not None and ln.y1 <= ctx.label.y0 + 1:
        return "page-head"
    if LAST_UPDATED_RE.match(ln.text) or READING_TIME_RE.match(ln.text):
        return "meta"
    if norm in NAV_ALWAYS:
        return "nav"
    if band is not None and band[0] <= ln.cy <= band[1] and norm in NAV_BAND_STRINGS:
        return "nav-band"
    if STRAY_TIME_RE.match(ln.text):
        return "video-duration"
    return None


def _first_terminator(pages: list[PageLayout]) -> tuple[int, float] | None:
    for page in pages:
        hits = [ln for ln in page.lines if ln.bold and TERMINATOR_RE.match(ln.text.strip())]
        if hits:
            first = min(hits, key=lambda ln: (ln.y0, ln.x0))
            return page.number, first.y0
    return None


def _cut_after(page: PageLayout, cut: tuple[int, float], result: CleanedDocument) -> None:
    """Drop everything at/after the terminator (later pages entirely, this page below it)."""
    keep: list[Line] = []
    for ln in page.lines:
        if page.number == cut[0] and ln.y0 < cut[1] - 0.5:
            keep.append(ln)
        else:
            result.removed.append((page.number, "footer", ln.text))
    page.lines = keep


def clean_document(pages: list[PageLayout]) -> CleanedDocument:
    """Remove chrome from every page in place; only content lines remain in `page.lines`."""
    first = pages[0]
    meta = ChromeMeta(content_left=_find_content_left(first))
    meta.title, title_lines, label = _find_title(first)
    running = _running_lines(pages)
    meta.running_text = sorted({ln.text for ln in running})
    top = [ln.y1 for ln in running if ln.y1 <= TOP_ZONE]
    meta.margin_top = (max(top) + 2.0) if top else 0.0

    ctx = _PageContext(meta, running, title_lines, label)
    result = CleanedDocument(pages=pages, meta=meta)
    for page in pages:
        band = _nav_band(page)
        keep: list[Line] = []
        for ln in page.lines:
            reason = _line_reason(ln, page, ctx, band)
            if reason == "meta" and LAST_UPDATED_RE.match(ln.text):
                meta.last_updated_text = ln.text
            if reason:
                result.removed.append((page.number, reason, ln.text))
            else:
                keep.append(ln)
        toc = _drop_toc(keep)
        result.removed.extend((page.number, "toc", ln.text) for ln in toc)
        page.lines = [ln for ln in keep if ln not in toc]

    result.terminated_at = _first_terminator(pages)
    if result.terminated_at is not None:
        for page in pages:
            if page.number >= result.terminated_at[0]:
                _cut_after(page, result.terminated_at, result)
    return result
