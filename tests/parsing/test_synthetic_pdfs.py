"""Parser behaviour on tiny hand-drawn PDFs (no corpus needed, so these always run in CI)."""

from pathlib import Path

import pymupdf

from rag.parsing import ParsedDocument
from rag.parsing.layout import extract_page
from tests.parsing import pdf_factory as factory

CHROME_STRINGS = (
    "Sign In",
    "Academy",
    "Marketplace Learn",
    "Bookmark",
    "Reading time",
    "Related guides",
    "Privacy Policy",
    "Walmart Digital Museum",
    "12/23/26",
    "https://",
    "01:52",
)


def _table_items(doc: ParsedDocument, column: str) -> list[str]:
    return [b.meta["item"] for b in doc.table_rows() if b.meta["column"] == column]


# ---- chrome removal -------------------------------------------------------------------------
def test_chrome_is_removed_from_every_block(chrome_doc: ParsedDocument) -> None:
    for block in chrome_doc.blocks:
        for chrome in CHROME_STRINGS:
            assert chrome not in block.text, f"{chrome!r} leaked into {block.kind}: {block.text!r}"


def test_content_survives_chrome_removal(chrome_doc: ParsedDocument) -> None:
    texts = [b.text for b in chrome_doc.blocks]
    assert "Sellers must keep listings accurate at all times." in texts
    assert "Appeals are reviewed in the order received." in texts  # page 2 body kept


def test_title_and_last_updated_come_from_the_page_head(chrome_doc: ParsedDocument) -> None:
    assert chrome_doc.title == "Chrome Test Guide"
    assert chrome_doc.last_updated == "2026-03-05"


def test_headings_carry_section_paths(chrome_doc: ParsedDocument) -> None:
    paragraph = next(b for b in chrome_doc.blocks if b.kind == "paragraph")
    assert paragraph.section_path == ["What is the policy?"]


def test_unknown_files_default_to_policy_with_a_warning(chrome_doc: ParsedDocument) -> None:
    assert chrome_doc.doc_type == "policy"
    assert any("not in registry" in w for w in chrome_doc.warnings)


# ---- borderless tri-state table -------------------------------------------------------------
def test_tri_state_cells_land_in_their_own_column(tri_state_doc: ParsedDocument) -> None:
    """Linear text order interleaves columns; position must decide (the Firearms bug)."""
    assert _table_items(tri_state_doc, "Allowed") == ["Firearm cleaning kits", "Gun cases"]
    assert _table_items(tri_state_doc, "Prohibited") == ["Firearms and guns", "Silencers"]
    assert _table_items(tri_state_doc, "Allowed with restriction") == ["Gun safes"]


def test_cleaning_kits_are_not_prohibited(tri_state_doc: ParsedDocument) -> None:
    assert "Firearm cleaning kits" not in _table_items(tri_state_doc, "Prohibited")


def test_table_rows_are_self_contained_lines(tri_state_doc: ParsedDocument) -> None:
    texts = {b.text for b in tri_state_doc.table_rows()}
    assert "[Table: Policy basics | Column: Allowed] Firearm cleaning kits" in texts


def test_table_rows_inherit_the_column_in_their_section_path(tri_state_doc: ParsedDocument) -> None:
    kit = next(b for b in tri_state_doc.table_rows() if "cleaning kits" in b.text)
    assert kit.section_path == ["Policy basics", "Allowed"]


# ---- table split across pages ---------------------------------------------------------------
def test_split_table_has_one_row_per_status(split_table_doc: ParsedDocument) -> None:
    keys = [b.meta["row_key"] for b in split_table_doc.table_rows()]
    assert keys == ["Suppression", "Pause", "Suspension", "Termination"]


def test_split_table_drops_the_repeated_header(split_table_doc: ParsedDocument) -> None:
    assert "Status" not in [b.meta["row_key"] for b in split_table_doc.table_rows()]
    assert len(split_table_doc.tables) == 1
    assert split_table_doc.tables[0]["header"] == ["Status", "Definition"]


def test_split_table_rows_keep_their_page_and_definition(split_table_doc: ParsedDocument) -> None:
    rows = {b.meta["row_key"]: b for b in split_table_doc.table_rows()}
    assert rows["Pause"].page_start == 1
    assert rows["Suspension"].page_start == 2
    assert rows["Termination"].meta["cells"]["Definition"] == "Selling privileges are revoked."


# ---- call-outs and FAQs ---------------------------------------------------------------------
def test_callout_continuing_onto_next_page_stays_one_block(callout_doc: ParsedDocument) -> None:
    callouts = [b for b in callout_doc.blocks if b.kind == "callout"]
    assert len(callouts) == 1
    callout = callouts[0]
    assert (callout.page_start, callout.page_end) == (1, 2)
    assert factory.CALLOUT_FIRST in callout.text
    assert factory.CALLOUT_SECOND in callout.text
    assert callout.section_path == ["Additional guidelines"]  # attached to its parent section


def test_faq_pairs_and_empty_answers(callout_doc: ParsedDocument) -> None:
    questions = [b for b in callout_doc.blocks if b.kind == "faq_question"]
    answers = [b for b in callout_doc.blocks if b.kind == "faq_answer"]
    assert [q.text for q in questions] == [
        "Can I appeal a termination?",
        "Where do I find my case?",
    ]
    assert [q.meta["empty_answer"] for q in questions] == [False, True]
    assert [a.text for a in answers] == ["Terminated selling privileges cannot be appealed."]
    assert callout_doc.empty_faq_count() == 1
    assert any("empty FAQ answer" in w for w in callout_doc.warnings)


# ---- a word wrapped onto the baseline of the neighbouring column ------------------------------
def test_wrap_scenario_fuses_fragments_across_the_column_rule(tmp_path: Path) -> None:
    """Guards the fixture: the bug only exists if the layer fuses the two fragments."""
    path = factory.wrapped_boundary_guide(tmp_path / "wrapped.pdf")
    with pymupdf.open(path) as pdf:
        layout = extract_page(pdf[0], 1)
    fused = [ln for ln in layout.lines if len(ln.parts) > 1]
    assert [ln.text.endswith(factory.WRAP_STANDARD_TAIL) for ln in fused] == [True]
    assert fused[0].x0 < factory.WRAP_EDGE < fused[0].x1


def test_wrapped_last_word_stays_in_its_own_column(wrapped_doc: ParsedDocument) -> None:
    rows = {b.meta["row_key"]: b.meta["cells"] for b in wrapped_doc.table_rows()}
    cells = next(c for key, c in rows.items() if key.startswith("Orders"))
    assert cells["Standard"] == "Maintain 2% or below."
    assert cells["Definition"].startswith("Orders ww")
    assert "below" not in cells["Definition"]
    plain = [c["Standard"] for key, c in rows.items() if key.startswith("Plain")]
    assert plain == [factory.WRAP_STANDARD_TAIL] * 3  # lone words are untouched
    assert [w for w in wrapped_doc.warnings if "not in registry" not in w] == []
