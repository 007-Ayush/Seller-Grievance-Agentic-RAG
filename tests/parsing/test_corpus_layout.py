"""Layout regressions on the real corpus: column assignment, reading order, page numbers.

Skipped when the gitignored PDFs are not present (the synthetic look-alikes in
`test_synthetic_pdfs.py` / `test_units.py` cover the same mechanisms in CI).
"""

import re

import pytest

from rag.parsing import ParsedDocument
from rag.parsing.models import Block
from rag.parsing.render import to_markdown
from tests.parsing.corpus_paths import corpus_present

pytestmark = pytest.mark.skipif(not corpus_present, reason="data/corpus/real/*.pdf not present")

PERFORMANCE = "policy__seller-performance-standards__2026-12-21"
OVERVIEW = "policy__prohibited-products-overview__2026-06-05"
COSMETICS = "policy__prohibited-cosmetics__2026-07-09"
WFS_RETURNS = "guide__wfs-returns-reimbursement-disputes__2026-04-02"
PRE_APPROVAL = "Categories that require pre-approval"
SELECT_TYPES = "Select product types within these categories:"
SELECT_TYPE_CHILDREN = [
    "Over-the-counter (OTC) Drugs",
    "Dietary supplements",
    "Medical devices",
    "Personal care and beauty",
    "Pet",
    "Baby",
]

METRIC_THRESHOLDS = [
    ("Cancellation Rate", "2% or below"),
    ("On-Time Delivery Rate", "90% or above"),
    ("Valid Tracking Rate", "99% or above"),
    ("Seller Response Rate", "95% or above"),
    ("Negative Feedback Rate", "2% or below"),
    ("Return Rate", "6% or below"),
    ("Item Not Received Rate", "2% or below"),
    ("Late Shipment Rate", "5% or below"),
]
# Docs whose blocks are NOT in ascending page order, on purpose (see the test below).
COLUMN_MAJOR_ACROSS_PAGES = {OVERVIEW}
DANGLING_END = re.compile(r"\b(?:or|and|the|of|a|to|that|for|with|in|is|are)$")


def _cells(doc: ParsedDocument) -> dict[str, dict[str, str]]:
    return {b.meta["row_key"]: b.meta["cells"] for b in doc.table_rows() if b.meta["table_id"] == 0}


# ---- wrapped words / column assignment --------------------------------------------------------
@pytest.mark.parametrize(("metric", "threshold"), METRIC_THRESHOLDS)
def test_performance_metric_keeps_its_threshold_in_the_standard_cell(
    corpus: dict[str, ParsedDocument], metric: str, threshold: str
) -> None:
    cells = _cells(corpus[PERFORMANCE])[metric]
    assert cells["Seller standard"].startswith(f"Maintain a rate of {threshold}"), cells
    assert cells["Seller standard"].endswith(".")


@pytest.mark.parametrize(("metric", "threshold"), METRIC_THRESHOLDS)
def test_performance_definition_is_free_of_column_spill(
    corpus: dict[str, ParsedDocument], metric: str, threshold: str
) -> None:
    definition = _cells(corpus[PERFORMANCE])[metric]["Definition"]
    assert definition[0].isupper(), definition  # no lowercase fragment up front
    assert not definition.lower().startswith("below")
    assert not re.search(r"\b(?:below|above)\.", definition), definition


def test_negative_feedback_definition_reads_as_one_sentence(
    corpus: dict[str, ParsedDocument],
) -> None:
    cells = _cells(corpus[PERFORMANCE])["Negative Feedback Rate"]
    assert cells["Definition"] == (
        "The rate of orders sold in the past 60 days that receive a one- or two-star "
        "customer rating."
    )
    assert cells["Seller standard"] == "Maintain a rate of 2% or below."


def test_no_record_table_cell_is_a_sentence_fragment(corpus: dict[str, ParsedDocument]) -> None:
    """A word that wrapped into the wrong column leaves a lowercase start / dangling end."""
    suspects = [
        (doc.doc_id, block.meta["row_key"], header, text[:40])
        for doc in corpus.values()
        for block in doc.table_rows()
        if block.meta["mode"] == "rows"
        for header, text in block.meta["cells"].items()
        if text and (text[0].islower() or DANGLING_END.search(text))
    ]
    assert suspects == []


# ---- reading order of two-column lists --------------------------------------------------------
def _pre_approval_items(doc: ParsedDocument) -> list[Block]:
    return [b for b in doc.blocks if b.kind == "list_item" and b.section_path[-1] == PRE_APPROVAL]


def test_pre_approval_children_follow_their_parent(corpus: dict[str, ParsedDocument]) -> None:
    items = _pre_approval_items(corpus[OVERVIEW])
    order = [b.text for b in items]
    parent = order.index(SELECT_TYPES)
    for child in ("Over-the-counter (OTC) Drugs", "Dietary supplements", "Baby"):
        assert order.index(child) > parent, f"{child!r} came before its parent"
        assert items[order.index(child)].meta["level"] == 2
    assert items[parent].meta["level"] == 1
    # children stay in source order and directly behind the parent (no interleaving)
    assert order[parent + 1 : parent + 1 + len(SELECT_TYPE_CHILDREN)] == SELECT_TYPE_CHILDREN


def test_pre_approval_children_never_hang_under_a_left_column_category(
    corpus: dict[str, ParsedDocument],
) -> None:
    """The nearest level-1 item above every nested bullet must be its real parent."""
    owner = None
    for block in _pre_approval_items(corpus[OVERVIEW]):
        if block.meta["level"] == 1:
            owner = block.text
        else:
            assert owner == SELECT_TYPES, (owner, block.text)


def test_pre_approval_left_column_keeps_its_order_across_the_page_break(
    corpus: dict[str, ParsedDocument],
) -> None:
    order = [b.text for b in _pre_approval_items(corpus[OVERVIEW])]
    expected = ["Books", "Ingestible products", "Topical products", "Fragrances", "Software"]
    positions = [order.index(name) for name in expected]
    assert positions == sorted(positions)
    assert order.index("Custom content") < order.index(SELECT_TYPES)


# ---- page numbers and page markers ------------------------------------------------------------
def test_blocks_carry_a_sane_page_range(corpus: dict[str, ParsedDocument]) -> None:
    for doc in corpus.values():
        bad = [b.text[:40] for b in doc.blocks if not 1 <= b.page_start <= b.page_end]
        assert bad == [], doc.doc_id
        assert max(b.page_end for b in doc.blocks) <= doc.page_count


def test_blocks_come_out_in_page_order(corpus: dict[str, ParsedDocument]) -> None:
    """Column-by-column table emission used to jump back to an earlier page."""
    for doc in corpus.values():
        if doc.doc_id in COLUMN_MAJOR_ACROSS_PAGES:
            continue
        pages = [b.page_start for b in doc.blocks]
        assert pages == sorted(pages), doc.doc_id


def test_two_column_list_is_read_column_major_across_pages(
    corpus: dict[str, ParsedDocument],
) -> None:
    """The one deliberate exception to page order: the left column, then the right column."""
    items = _pre_approval_items(corpus[OVERVIEW])
    by_text = {b.text: b for b in items}
    assert by_text["Ingestible products"].page_start == 4
    assert by_text["Topical products"].page_start == 5
    assert by_text[SELECT_TYPES].page_start == 4
    assert by_text["Dietary supplements"].page_start == 5


def test_cosmetics_column_tables_do_not_jump_back_to_earlier_pages(
    corpus: dict[str, ParsedDocument],
) -> None:
    rows = [b for b in corpus[COSMETICS].table_rows() if b.meta["mode"] == "columns"]
    pages = [b.page_start for b in rows]
    assert len(set(pages)) > 1  # the table really spans pages
    assert pages == sorted(pages)


def test_page_marker_never_sits_between_a_faq_question_and_its_answer(
    corpus: dict[str, ParsedDocument],
) -> None:
    for doc in corpus.values():
        markdown = to_markdown(doc)
        assert not re.search(r"\*\*Q: [^\n]*\n\n<!-- page", markdown), doc.doc_id


def test_page_markers_only_move_forward(corpus: dict[str, ParsedDocument]) -> None:
    for doc in corpus.values():
        pages = [int(p) for p in re.findall(r"<!-- page (\d+) -->", to_markdown(doc))]
        assert pages == sorted(set(pages)), doc.doc_id


# ---- warnings vs. notes -----------------------------------------------------------------------
def test_no_document_has_warnings(corpus: dict[str, ParsedDocument]) -> None:
    assert [(d.doc_id, w) for d in corpus.values() for w in d.warnings] == []


def test_verified_source_quirks_are_notes_not_warnings(corpus: dict[str, ParsedDocument]) -> None:
    returns = corpus[WFS_RETURNS]
    assert len(returns.infos) == 3
    assert all("empty 'Details'" in note for note in returns.infos)
    fees = next(d for d in corpus.values() if d.doc_id.startswith("policy__wfs-fees__"))
    assert sum("header has empty cells" in note for note in fees.infos) == 2
    suppression = next(d for d in corpus.values() if "suppression-pause" in d.doc_id)
    assert any("continuation without repeated header" in note for note in suppression.infos)
