"""Parser behaviour on the real (gitignored) corpus. Skipped when the PDFs are not present."""

import re

import pytest

from rag.parsing import ParsedDocument
from rag.parsing.registry import ENTRIES
from tests.parsing.corpus_paths import corpus_present

pytestmark = pytest.mark.skipif(not corpus_present, reason="data/corpus/real/*.pdf not present")

FIREARMS = "policy__prohibited-firearms__2025-12-11"
SUPPRESSION = "policy__suppression-pause-suspension-termination__2026-10-02"
PERFORMANCE = "policy__seller-performance-standards__2026-12-21"
REFERRAL_FEES = "fee_schedule__referral-fees-contract-categories__2026-12-21"
TERMS = "terms__marketplace-terms-of-use__2024-06-03"
APPEAL_ACCOUNT = "guide__appeal-account-suspension-suppression__2025-12-09"
FORBIDDEN = ("Sign In", "Walmart Digital Museum", "Bookmark", "Reading time")
STATUSES = ["Suppression", "Pause", "Suspension", "Termination"]
RATE_TYPES = {"flat", "tiered_cliff", "tiered_marginal", "mixed"}


def _rows(doc: ParsedDocument, table: int = 0) -> list:
    return [b for b in doc.table_rows() if b.meta["table_id"] == table]


def _faq_answers(doc: ParsedDocument) -> str:
    return " ".join(b.text for b in doc.blocks if b.kind == "faq_answer")


def test_every_registered_document_was_parsed(corpus: dict[str, ParsedDocument]) -> None:
    expected = {e.canonical_name for e in ENTRIES if "{date}" not in e.canonical_name}
    assert expected <= set(corpus)


def test_unregistered_files_are_flagged(corpus: dict[str, ParsedDocument]) -> None:
    assert not [
        d.source_file for d in corpus.values() if any("not in registry" in w for w in d.warnings)
    ]


# ---- chrome ---------------------------------------------------------------------------------
def test_no_block_contains_chrome(corpus: dict[str, ParsedDocument]) -> None:
    leaks = [
        (doc.doc_id, word, block.text[:50])
        for doc in corpus.values()
        for block in doc.blocks
        for word in FORBIDDEN
        if word in block.text
    ]
    assert leaks == []


def test_no_stray_video_durations(corpus: dict[str, ParsedDocument]) -> None:
    stray = re.compile(r"^\d{1,2}:\d{2}$")
    assert [b.text for d in corpus.values() for b in d.blocks if stray.match(b.text)] == []


# ---- metadata -------------------------------------------------------------------------------
def test_every_document_has_a_title(corpus: dict[str, ParsedDocument]) -> None:
    assert [d.doc_id for d in corpus.values() if not d.title.strip()] == []


def test_learn_guides_have_last_updated(corpus: dict[str, ParsedDocument]) -> None:
    missing = [d.doc_id for d in corpus.values() if d.doc_type != "terms" and not d.last_updated]
    assert missing == []


def test_canonical_ids_carry_the_pdf_date(corpus: dict[str, ParsedDocument]) -> None:
    mismatched = [
        d.doc_id
        for d in corpus.values()
        if d.doc_type != "terms" and not d.doc_id.endswith(d.last_updated or "?")
    ]
    assert mismatched == []


def test_terms_of_use_reads_both_date_forms(corpus: dict[str, ParsedDocument]) -> None:
    terms = corpus[TERMS]
    assert terms.version_label == "Rev6.3.24"
    assert terms.last_updated == "2024-06-03"
    assert terms.date_confirmed is False
    assert terms.doc_type == "terms"


def test_terms_of_use_keeps_numbered_sections(corpus: dict[str, ParsedDocument]) -> None:
    headings = [b.text for b in corpus[TERMS].blocks if b.kind == "heading"]
    assert [h for h in headings if re.match(r"^\d+\.", h)][:3] == [
        "1. Introduction",
        "2. Your Use of Marketplace",
        "3. Content and Ideas",
    ]
    assert any(h.startswith("A. ") for h in headings)  # A/B/C sub-sections


def test_account_appeal_guide_is_a_guide_with_its_own_date(
    corpus: dict[str, ParsedDocument],
) -> None:
    doc = corpus[APPEAL_ACCOUNT]
    assert doc.doc_type == "guide"
    assert doc.title == "Appeal an account suspension or suppression"
    assert doc.last_updated == "2025-12-09"


# ---- tri-state tables -----------------------------------------------------------------------
def test_firearm_cleaning_kits_are_allowed_not_prohibited(
    corpus: dict[str, ParsedDocument],
) -> None:
    by_column: dict[str, list[str]] = {}
    for block in corpus[FIREARMS].table_rows():
        by_column.setdefault(block.meta["column"], []).append(block.meta["item"])
    assert any("cleaning kits" in item.lower() for item in by_column["Allowed"])
    assert not any("cleaning kits" in item.lower() for item in by_column["Prohibited"])


def test_tri_state_rows_are_self_contained(corpus: dict[str, ParsedDocument]) -> None:
    for doc in corpus.values():
        for block in doc.table_rows():
            if block.meta["mode"] == "columns":
                assert block.text.startswith("[Table: ")
                assert f"Column: {block.meta['column']}]" in block.text


# ---- cross-page tables ----------------------------------------------------------------------
def test_suppression_policy_has_exactly_four_status_rows(corpus: dict[str, ParsedDocument]) -> None:
    status_rows = _rows(corpus[SUPPRESSION], table=0)
    assert [b.meta["row_key"] for b in status_rows] == STATUSES
    assert all(b.meta["cells"]["Definition"] for b in status_rows)


def test_suppression_communications_table_covers_all_statuses(
    corpus: dict[str, ParsedDocument],
) -> None:
    assert [b.meta["row_key"] for b in _rows(corpus[SUPPRESSION], table=1)] == STATUSES


def test_performance_standards_have_eight_metrics_of_five_cells(
    corpus: dict[str, ParsedDocument],
) -> None:
    rows = _rows(corpus[PERFORMANCE])
    assert len(rows) == 8
    for row in rows:
        assert len(row.meta["cells"]) == 5
        assert all(row.meta["cells"].values()), row.meta["row_key"]


def test_on_time_delivery_is_one_merged_row(corpus: dict[str, ParsedDocument]) -> None:
    rows = [b for b in _rows(corpus[PERFORMANCE]) if "On-Time Delivery" in b.meta["row_key"]]
    assert len(rows) == 1
    assert rows[0].page_end > rows[0].page_start  # it spans the page break


def test_referral_fee_schedule_has_35_rated_categories(corpus: dict[str, ParsedDocument]) -> None:
    rows = _rows(corpus[REFERRAL_FEES])
    assert len(rows) == 35
    assert len({b.meta["category"] for b in rows}) == 35  # repeated headers did not duplicate
    assert all("%" in b.meta["rate"] for b in rows)
    assert {b.meta["rate_type"] for b in rows} <= RATE_TYPES


def test_referral_fee_rate_types_and_exceptions(corpus: dict[str, ParsedDocument]) -> None:
    rows = {b.meta["category"]: b.meta for b in _rows(corpus[REFERRAL_FEES])}
    assert rows["Books"]["rate_type"] == "flat"
    assert rows["Apparel & Accessories"]["rate_type"] == "tiered_cliff"
    assert rows["Watches"]["rate_type"] == "tiered_marginal"
    assert rows["Office Products"]["rate_type"] == "mixed"
    assert "printer cartridges" in rows["Office Products"]["rate"]  # exception kept verbatim


def test_referral_fee_faq_is_answered(corpus: dict[str, ParsedDocument]) -> None:
    # The current PDF answers its one FAQ; empty-answer flagging is covered by the synthetic PDFs.
    doc = corpus[REFERRAL_FEES]
    assert doc.empty_faq_count() == 0
    assert _faq_answers(doc).strip() == "Yes."


# ---- FAQs -----------------------------------------------------------------------------------
def test_suppression_faq_says_termination_cannot_be_appealed(
    corpus: dict[str, ParsedDocument],
) -> None:
    assert "Terminated selling privileges cannot be appealed" in _faq_answers(corpus[SUPPRESSION])


def test_performance_faq_says_termination_is_not_appealable(
    corpus: dict[str, ParsedDocument],
) -> None:
    assert re.search(r"termination aren.t accepted", _faq_answers(corpus[PERFORMANCE]))


def test_faq_questions_are_paired_with_answers_unless_flagged(
    corpus: dict[str, ParsedDocument],
) -> None:
    for doc in corpus.values():
        questions = [b for b in doc.blocks if b.kind == "faq_question"]
        answered = {b.meta["faq_id"] for b in doc.blocks if b.kind == "faq_answer"}
        for question in questions:
            if question.meta["faq_id"] not in answered:
                assert question.meta["empty_answer"] is True, (doc.doc_id, question.text)
