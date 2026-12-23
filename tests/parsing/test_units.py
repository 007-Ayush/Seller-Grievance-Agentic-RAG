"""Pure-function tests: dates, rate types, registry matching, model round trips."""

import pytest

from rag.parsing import ParsedDocument
from rag.parsing.grids import Grid
from rag.parsing.layout import Bullet, Line, fuse_lines
from rag.parsing.models import Block
from rag.parsing.pdf_parser import parse_date, parse_revision
from rag.parsing.registry import lookup
from rag.parsing.render import to_markdown
from rag.parsing.tables import LogicalTable, TableRow, classify_rate_type, table_blocks


# ---- dates ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("Last updated on December 9, 2025", "2025-12-09"),
        ("Last Updated: June 3, 2024", "2024-06-03"),
        ("Last updated on Mar 5, 2026", "2026-03-05"),
        ("Reading time: 4 min", None),
        ("Last updated on Smarch 40, 2026", None),
    ],
)
def test_parse_date(text: str, iso: str | None) -> None:
    assert parse_date(text) == iso


def test_parse_revision_stamp() -> None:
    assert parse_revision("Rev6.3.24") == ("Rev6.3.24", "2024-06-03")
    assert parse_revision("Rev 12.31.25") == ("Rev12.31.25", "2025-12-31")
    assert parse_revision("no stamp here") is None


# ---- referral-fee rate types ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        ("15%", "flat"),
        (
            "8% for items with a total sales price of $10 or less; 15% for items with a total "
            "sales price greater than $10",
            "tiered_cliff",
        ),
        (
            "15% for the portion of the total sales price up to $100; 8% for the portion of the "
            "total sales price greater than $100",
            "tiered_marginal",
        ),
        ("15% except 12% for printer cartridges", "mixed"),
        ("see contract", "unknown"),
    ],
)
def test_classify_rate_type(rate: str, expected: str) -> None:
    assert classify_rate_type(rate) == expected


# ---- registry -------------------------------------------------------------------------------
def test_registry_tolerates_curly_apostrophe() -> None:
    curly, warns = lookup("Prohibited Product Policy- Children’s Products.pdf")
    straight, _ = lookup("Prohibited Product Policy- Children's Products.pdf")
    assert warns == []
    assert curly is straight
    assert curly.canonical_name == "policy__prohibited-childrens-products__2025-12-11"


def test_registry_tolerates_the_privileges_typo() -> None:
    entry, warns = lookup("Seller privilages.pdf")
    assert warns == []
    assert entry.canonical_name == "guide__selling-privileges__2026-12-16"
    assert entry.doc_type == "guide"


def test_registry_marks_terms_date_as_inferred() -> None:
    entry, _ = lookup("WalmartMarketplace_TermsofUse.pdf")
    assert entry.doc_type == "terms"
    assert entry.date_confirmed is False


def test_registry_unknown_file_defaults_to_policy_with_warning() -> None:
    entry, warns = lookup("Mystery Document.pdf")
    assert entry.doc_type == "policy"
    assert len(warns) == 1


# ---- models ---------------------------------------------------------------------------------
def test_block_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="unknown block kind"):
        Block("sidebar", "x", [], 1, 1)


def test_parsed_document_round_trips_through_dict() -> None:
    doc = ParsedDocument(
        source_file="a.pdf",
        title="A",
        doc_type="guide",
        doc_id="guide__a__2026-01-01",
        last_updated="2026-01-01",
        version_label=None,
        blocks=[Block("table_row", "[Table: t | Column: c] x", ["t", "c"], 1, 2, {"column": "c"})],
        warnings=["w"],
        infos=["i"],
        page_count=2,
        date_confirmed=False,
    )
    assert ParsedDocument.from_dict(doc.to_dict()) == doc


# ---- column assignment ----------------------------------------------------------------------
def _line(
    x0: float, x1: float, text: str = "t", page: int = 1, bullet: Bullet | None = None
) -> Line:
    return Line(page, x0, 0.0, x1, 10.0, text, 9.0, False, False, bullet=bullet)


def test_column_is_chosen_by_overlap_not_by_the_left_edge() -> None:
    grid = Grid(page=1, x_edges=[0.0, 100.0, 200.0], top=0.0, bottom=50.0)
    assert grid.column_of(_line(98.0, 160.0)) == 1  # starts 2pt before the rule, lives right
    assert grid.column_of(_line(10.0, 99.0)) == 0
    assert grid.column_of(_line(60.0, 150.0)) == 1  # 50pt on the right, 40pt on the left


def test_fused_line_is_split_at_the_column_rule() -> None:
    grid = Grid(page=1, x_edges=[0.0, 100.0, 200.0], top=0.0, bottom=50.0)
    left, right = _line(10.0, 90.0, "that"), _line(105.0, 140.0, "below.")
    fused = fuse_lines([left, right])
    fused.bullet = Bullet(4.0, True)  # bullets are attached after fusing
    pieces = grid.pieces(fused)
    assert [(p.text, grid.column_of(p)) for p in pieces] == [("that", 0), ("below.", 1)]
    assert pieces[0].bullet is not None  # the bullet stays with the first piece


def test_fused_line_inside_one_column_stays_whole() -> None:
    grid = Grid(page=1, x_edges=[0.0, 100.0, 200.0], top=0.0, bottom=50.0)
    fused = fuse_lines([_line(10.0, 40.0, "a"), _line(45.0, 90.0, "b")])
    assert grid.pieces(fused) == [fused]


# ---- reading order and page numbers in column tables ----------------------------------------
def _item(page: int, text: str) -> Line:
    return _line(10.0, 60.0, text, page=page, bullet=Bullet(5.0, True))


def test_column_table_blocks_are_emitted_page_by_page() -> None:
    """Rows used to come out column by column: page 1, 2, then back to page 1, 2."""
    cells = [[_item(1, "A1"), _item(2, "A2")], [_item(1, "B1"), _item(2, "B2")]]
    table = LogicalTable(0, "T", ["T"], ["Prohibited", "Allowed"], [0.0, 50.0, 100.0], 1, "rules")
    table.rows.append(TableRow(cells, 1, 2))
    blocks = table_blocks(table).blocks
    assert [b.meta["item"] for b in blocks] == ["A1", "B1", "A2", "B2"]
    assert [(b.page_start, b.page_end) for b in blocks] == [(1, 1), (1, 1), (2, 2), (2, 2)]


# ---- rendering ------------------------------------------------------------------------------
def _doc(blocks: list[Block]) -> ParsedDocument:
    return ParsedDocument("a.pdf", "A", "guide", "guide__a__2026-01-01", None, None, blocks=blocks)


def test_page_marker_never_splits_a_faq_question_from_its_answer() -> None:
    markdown = to_markdown(
        _doc(
            [
                Block("heading", "FAQ", ["FAQ"], 1, 1, {"level": 2}),
                Block("faq_question", "Why?", ["FAQ"], 1, 1, {"faq_id": 1, "empty_answer": False}),
                Block("faq_answer", "Because.", ["FAQ"], 2, 2, {"faq_id": 1, "question": "Why?"}),
                Block("paragraph", "Next topic.", ["FAQ"], 2, 2),
            ]
        )
    )
    question, answer = markdown.index("**Q: Why?**"), markdown.index("A: Because.")
    assert "<!--" not in markdown[question:answer]
    assert markdown.index("<!-- page 2 -->") > answer  # announced at the next boundary instead


def test_page_markers_only_move_forward() -> None:
    blocks = [Block("paragraph", f"p{page}", [], page, page) for page in (1, 2, 1, 3)]
    markers = [line for line in to_markdown(_doc(blocks)).splitlines() if "<!--" in line]
    assert markers == ["<!-- page 1 -->", "<!-- page 2 -->", "<!-- page 3 -->"]
