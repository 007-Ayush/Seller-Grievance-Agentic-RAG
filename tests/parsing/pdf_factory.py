"""Tiny synthetic "Chrome print-to-PDF of a Learn guide" builders for the parser tests.

Real corpus PDFs are gitignored, so unit tests draw look-alikes with PyMuPDF: a landscape
page with a left nav sidebar, a repeated header/footer, and the content column at x=250.
Each builder returns the path of the PDF it wrote.
"""

from collections.abc import Callable
from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 842.0, 595.0
CONTENT_X = 250.0
GRAY = (0.9, 0.9, 0.9)
SIDEBAR = ("Marketplace Learn", "Sign In", "Home", "Academy", "Guides", "Events")
FOOTER_CARDS = ("Privacy Policy", "Walmart Digital Museum", "Follow us")

PageDrawer = Callable[["Canvas"], None]


class Canvas:
    """Thin drawing helper around one PyMuPDF page (y is the text baseline)."""

    def __init__(self, page: pymupdf.Page) -> None:
        self.page = page

    def text(self, x: float, y: float, text: str, size: float = 9.0, bold: bool = False) -> None:
        font = "hebo" if bold else "helv"
        self.page.insert_text((x, y), text, fontsize=size, fontname=font)

    def dot(self, x: float, y: float) -> None:
        """A filled bullet dot; `y` is the baseline of the line it introduces."""
        self.page.draw_circle((x, y - 3.0), 1.8, color=None, fill=(0, 0, 0))

    def hrule(self, x0: float, x1: float, y: float) -> None:
        self.page.draw_rect(pymupdf.Rect(x0, y, x1, y + 0.8), color=None, fill=GRAY)

    def vrule(self, x: float, y0: float, y1: float) -> None:
        self.page.draw_rect(pymupdf.Rect(x, y0, x + 0.8, y1), color=None, fill=GRAY)

    def box(self, rect: pymupdf.Rect) -> None:
        """A call-out background; Chrome emits these as images, so we do too."""
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        pix.set_rect(pix.irect, (240, 240, 240))
        self.page.insert_image(rect, pixmap=pix, keep_proportion=False)

    def chrome(self, number: int, total: int, sidebar: bool = True) -> None:
        """Print header, URL footer and the left navigation column."""
        self.text(20, 14, "12/23/26, 10:45 AM", 8)
        self.text(400, 14, "Guides | Marketplace Learn", 8)
        self.text(
            20, PAGE_H - 14, f"https://marketplacelearn.walmart.com/guides/x  {number}/{total}", 8
        )
        if sidebar:
            for i, label in enumerate(SIDEBAR):
                self.text(20, 70 + 16 * i, label)

    def learn_head(self, title: str, updated: str) -> None:
        """Page-1 title block; its left edge also tells the cleaner where content starts."""
        self.text(CONTENT_X, 70, "Guide", 8)
        self.text(CONTENT_X, 95, title, 20, bold=True)
        self.text(CONTENT_X, 115, f"Last updated on {updated}", 8)
        self.text(CONTENT_X, 127, "Reading time: 3 min", 8)
        self.text(CONTENT_X + 120, 127, "Bookmark", 8)

    def footer_cards(self, y: float) -> None:
        self.text(CONTENT_X, y, "Related guides", 12, bold=True)
        for i, card in enumerate(FOOTER_CARDS):
            self.text(CONTENT_X, y + 20 + 14 * i, card)


def build_pdf(path: Path, pages: list[PageDrawer]) -> Path:
    """Render one drawer per page (chrome included by the drawer) into `path`."""
    doc = pymupdf.open()
    for draw in pages:
        draw(Canvas(doc.new_page(width=PAGE_W, height=PAGE_H)))
    doc.save(path)
    doc.close()
    return path


# ---- scenario 1: chrome on every page ------------------------------------------------------
def chrome_guide(path: Path) -> Path:
    def page1(c: Canvas) -> None:
        c.chrome(1, 2)
        c.learn_head("Chrome Test Guide", "March 5, 2026")
        c.text(CONTENT_X, 160, "What is the policy?", 16, bold=True)
        c.text(CONTENT_X, 180, "Sellers must keep listings accurate at all times.")
        c.text(CONTENT_X + 50, 300, "01:52", 8)

    def page2(c: Canvas) -> None:
        c.chrome(2, 2)
        c.text(CONTENT_X, 60, "Appeals are reviewed in the order received.")
        c.footer_cards(200)

    return build_pdf(path, [page1, page2])


# ---- scenario 2: borderless tri-state table (the Firearms bug) -----------------------------
COLS = (CONTENT_X, 420.0, 590.0)
TRI_STATE = {
    "Prohibited": ["Firearms and guns", "Silencers"],
    "Allowed with restriction": ["Gun safes"],
    "Allowed": ["Firearm cleaning kits", "Gun cases"],
}


def tri_state_guide(path: Path) -> Path:
    def page1(c: Canvas) -> None:
        c.chrome(1, 1)
        c.learn_head("Tri-state Guide", "June 1, 2026")
        c.text(CONTENT_X, 160, "Policy basics", 16, bold=True)
        for x, header in zip(COLS, TRI_STATE, strict=True):
            c.text(x + 8, 195, header, 9, bold=True)
        for x, header in zip(COLS, TRI_STATE, strict=True):
            for i, item in enumerate(TRI_STATE[header]):
                y = 225 + 18 * i
                c.dot(x + 8, y)
                c.text(x + 18, y, item)

    return build_pdf(path, [page1])


# ---- scenario 3: ruled table split across two pages with a repeated header ----------------
STATUS_ROWS = (
    ("Suppression", "Listings are non-transactable."),
    ("Pause", "Listings are paused until tasks are done."),
    ("Suspension", "The account is suspended."),
    ("Termination", "Selling privileges are revoked."),
)
X_EDGES = (CONTENT_X, 400.0, 800.0)


def _status_header(c: Canvas, y_top: float) -> None:
    c.text(X_EDGES[0] + 6, y_top + 15, "Status", 9, bold=True)
    c.text(X_EDGES[1] + 6, y_top + 15, "Definition", 9, bold=True)


def split_table_guide(path: Path) -> Path:
    def page1(c: Canvas) -> None:
        c.chrome(1, 2)
        c.learn_head("Split Table Guide", "October 2, 2026")
        c.text(CONTENT_X, 160, "What is the policy?", 16, bold=True)
        _status_header(c, 400)
        for y in (400, 425, 470):  # table top, header bottom, first row bottom
            c.hrule(X_EDGES[0], X_EDGES[2], y)
        # Chrome draws only the *interior* column rule (the outer edges come from the horizontal
        # rules). It runs off the page bottom because the print cuts the table here.
        c.vrule(X_EDGES[1], 400, PAGE_H)
        for i, (status, definition) in enumerate(STATUS_ROWS[:2]):
            y = 445 + 45 * i
            c.text(X_EDGES[0] + 6, y, status)
            c.text(X_EDGES[1] + 6, y, definition)

    def page2(c: Canvas) -> None:
        c.chrome(2, 2)
        top = 22.0  # a continuation starts right under the repeated print header
        _status_header(c, top)
        for y in (top, top + 25, top + 70, top + 115):
            c.hrule(X_EDGES[0], X_EDGES[2], y)
        c.vrule(X_EDGES[1], top, top + 115)
        for i, (status, definition) in enumerate(STATUS_ROWS[2:]):
            y = top + 48 + 45 * i
            c.text(X_EDGES[0] + 6, y, status)
            c.text(X_EDGES[1] + 6, y, definition)

    return build_pdf(path, [page1, page2])


# ---- scenario 4: a Notes call-out that continues on the next page --------------------------
CALLOUT_FIRST = "Submitting an appeal does not guarantee reinstatement."
CALLOUT_SECOND = "Walmart will contact you about the decision."


def callout_guide(path: Path) -> Path:
    def page1(c: Canvas) -> None:
        c.chrome(1, 2)
        c.learn_head("Callout Guide", "May 4, 2026")
        c.text(CONTENT_X, 160, "Additional guidelines", 16, bold=True)
        c.text(CONTENT_X, 180, "Follow the steps below to submit your appeal.")
        c.box(pymupdf.Rect(CONTENT_X - 4, 520, 800, PAGE_H - 24))
        c.text(CONTENT_X + 8, 536, "Notes:", 9, bold=True)
        c.text(CONTENT_X + 8, 550, CALLOUT_FIRST)

    def page2(c: Canvas) -> None:
        c.chrome(2, 2)
        c.box(pymupdf.Rect(CONTENT_X - 4, 30, 800, 60))
        c.text(CONTENT_X + 8, 48, CALLOUT_SECOND)
        c.text(CONTENT_X, 110, "Frequently asked questions", 16, bold=True)
        c.text(CONTENT_X + 10, 140, "Can I appeal a termination?", 11, bold=True)
        c.text(CONTENT_X + 10, 158, "Terminated selling privileges cannot be appealed.")
        c.text(CONTENT_X + 10, 190, "Where do I find my case?", 11, bold=True)

    return build_pdf(path, [page1, page2])


# ---- scenario 5: a wrapped word sits on the baseline of the next column's text -------------
WRAP_EDGE = X_EDGES[1]  # the column rule
WRAP_BAND_TOPS = (225.0, 250.0, 275.0, 300.0)  # row tops; the last row has two text lines
WRAP_BOTTOM = 350.0
WRAP_STANDARD_TAIL = "below."


def wrapped_boundary_guide(path: Path) -> Path:
    """Two columns where the end of column A's wrapped text almost touches column B's.

    Row 4 is `Orders` + a long unbreakable word (left column) next to `Maintain 2% or` +
    `below.` (right column), the long word and `below.` sharing a baseline just across the rule.
    That is how Negative Feedback Rate looks in the real PDF. Three more rows hold a lone
    `below.` so that the fragment ends on a right margin shared by 3+ other lines, the
    signature `merge_justified` takes for a justified line.
    """
    font = pymupdf.Font("helv")
    char_w = font.text_length("w", fontsize=9.0)
    long_word = "w" * int((WRAP_EDGE - 0.5 - (X_EDGES[0] + 6)) / char_w)

    def page1(c: Canvas) -> None:
        c.chrome(1, 1)
        c.learn_head("Wrapped Boundary Guide", "May 4, 2026")
        c.text(CONTENT_X, 160, "What is the policy?", 16, bold=True)
        c.text(X_EDGES[0] + 6, 215, "Definition", 9, bold=True)
        c.text(X_EDGES[1] + 6, 215, "Standard", 9, bold=True)
        for y in (200.0, *WRAP_BAND_TOPS, WRAP_BOTTOM):
            c.hrule(X_EDGES[0], X_EDGES[2], y)
        c.vrule(X_EDGES[1], 200, WRAP_BOTTOM)
        for i, top in enumerate(WRAP_BAND_TOPS[:3]):
            c.text(X_EDGES[0] + 6, top + 15, f"Plain row {i + 1}")
            c.text(X_EDGES[1] + 6, top + 15, WRAP_STANDARD_TAIL)
        top = WRAP_BAND_TOPS[3]
        c.text(X_EDGES[0] + 6, top + 15, "Orders")
        c.text(X_EDGES[0] + 6, top + 27, long_word)
        c.text(X_EDGES[1] + 6, top + 15, "Maintain 2% or")
        c.text(X_EDGES[1] + 6, top + 27, WRAP_STANDARD_TAIL)

    return build_pdf(path, [page1])
