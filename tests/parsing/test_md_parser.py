"""Front matter, Markdown parsing, clause references and dispatch by suffix."""

from pathlib import Path

import pytest

from rag.parsing import ParsedDocument, parse_file, parse_markdown
from rag.parsing.clause_refs import HeadingRefs, annotate_headings
from rag.parsing.frontmatter import FrontMatterError, split_front_matter
from rag.parsing.md_parser import plain
from rag.parsing.models import Block
from tests.parsing.factories import md_document

ACME = (
    Path(__file__).resolve().parents[2]
    / "data/corpus/synthetic/agreement__acme-seller-agreement__2026-01-15.md"
)


# ---- front matter ---------------------------------------------------------------------------
def test_front_matter_handles_quotes_booleans_dates_and_null() -> None:
    text = (
        "---\n"
        "# a comment\n"
        "doc_id: abc-2026-01-15\n"
        "version: '1.0'\n"
        'title: "Quoted: with colon"\n'
        "effective_date: 2026-01-15\n"
        "synthetic: true\n"
        "supersedes:\n"
        "note: it''s fine\n"
        "---\n"
        "body line\n"
    )
    fields, body, first_line = split_front_matter(text)
    assert fields == {
        "doc_id": "abc-2026-01-15",
        "version": "1.0",
        "title": "Quoted: with colon",
        "effective_date": "2026-01-15",  # dates stay strings
        "synthetic": True,
        "supersedes": None,
        "note": "it''s fine",  # only quoted scalars are unescaped
    }
    assert body == "body line"
    assert first_line == 11


def test_front_matter_absent_returns_whole_text() -> None:
    assert split_front_matter("# Title\n") == ({}, "# Title\n", 1)


@pytest.mark.parametrize("text", ["---\nkey: value\n", "---\nnot a pair\n---\n"])
def test_front_matter_errors_are_reported(text: str) -> None:
    with pytest.raises(FrontMatterError):
        split_front_matter(text)


def test_single_quoted_value_unescapes_doubled_quote() -> None:
    fields, _, _ = split_front_matter("---\nnote: 'it''s fine'\n---\n")
    assert fields["note"] == "it's fine"


# ---- the Acme agreement ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def acme() -> ParsedDocument:
    return parse_file(ACME)


def _by_ref(doc: ParsedDocument) -> dict[str, Block]:
    return {b.meta["clause_ref"]: b for b in doc.blocks if "clause_ref" in b.meta}


def test_acme_metadata_comes_from_front_matter(acme: ParsedDocument) -> None:
    assert acme.doc_id == "acme-seller-agreement-2026-01-15"
    assert acme.doc_family == "acme-seller-agreement"
    assert acme.doc_type == "agreement"
    assert (acme.version, acme.effective_date) == ("1.0", "2026-01-15")
    assert (acme.scope, acme.local_only) == ("synthetic", False)
    assert acme.title == "Acme Marketplace Seller Agreement"
    assert acme.supersedes is None
    assert len(acme.source_sha256) == 64
    assert acme.warnings == []


def test_acme_has_twenty_numbered_sections(acme: ParsedDocument) -> None:
    headings = [b for b in acme.blocks if b.kind == "heading"]
    assert [b.meta["clause_ref"] for b in headings] == [str(n) for n in range(1, 21)]
    assert headings[4].text == "5. Fees"
    assert headings[5].section_path == ["6. Payments, Payouts, Holds, Reserves and Payment Freezes"]


@pytest.mark.parametrize("ref", ["6(c)", "11(d)", "12(e)", "11(b)", "13(c)"])
def test_acme_clause_refs_exist(acme: ParsedDocument, ref: str) -> None:
    block = _by_ref(acme)[ref]
    assert block.kind == "list_item"
    number = ref.split("(")[0]
    assert block.section_path[0].startswith(f"{number}. ")


def test_acme_qualified_dispute_is_defined_at_1n(acme: ParsedDocument) -> None:
    block = _by_ref(acme)["1(n)"]
    assert block.text.startswith('(n) "Qualified Dispute" means')
    assert block.section_path == ["1. Definitions"]


def test_acme_sub_clauses_are_nested_under_their_clause(acme: ParsedDocument) -> None:
    refs = _by_ref(acme)
    assert refs["6(c)(ii)"].text.startswith("(ii) While a Payment Freeze")
    assert refs["6(c)(ii)"].meta["level"] == 2
    assert refs["4(c)(iii)"].text.startswith("(iii) take action")
    assert refs["1(i)"].meta["level"] == 1  # a top-level (i) is the ninth letter, not a numeral


def test_acme_banner_is_a_callout_and_bold_markers_are_gone(acme: ParsedDocument) -> None:
    callouts = [b for b in acme.blocks if b.kind == "callout"]
    assert len(callouts) == 1 and callouts[0].meta["label"] == "Disclaimer"
    assert callouts[0].text.startswith("SYNTHETIC DOCUMENT.")
    assert not any("**" in b.text for b in acme.blocks)


def test_acme_round_trips_through_json(acme: ParsedDocument) -> None:
    assert ParsedDocument.from_dict(acme.to_dict()) == acme


# ---- Markdown details -----------------------------------------------------------------------
def _parse(tmp_path: Path, body: str, **kwargs: str) -> ParsedDocument:
    path = tmp_path / "doc.md"
    path.write_text(md_document(body=body, **kwargs), encoding="utf-8")
    return parse_markdown(path)


def test_pipe_table_becomes_table_rows_like_the_pdf_parser(tmp_path: Path) -> None:
    body = (
        "## 5. Fees\n\n"
        "| Category | Rate | Notes |\n|---|---|---|\n"
        "| Books | 15% | flat |\n| Toys | 10% | |\n"
    )
    doc = _parse(tmp_path, body)
    rows = doc.table_rows()
    assert [r.meta["row_key"] for r in rows] == ["Books", "Toys"]
    assert rows[0].text == "[Table: 5. Fees | Row: Books] Rate: 15%; Notes: flat"
    assert rows[1].meta["cells"] == {"Category": "Toys", "Rate": "10%", "Notes": ""}
    assert rows[0].section_path == ["5. Fees"]
    assert doc.tables == [
        {
            "id": 0,
            "title": "5. Fees",
            "header": ["Category", "Rate", "Notes"],
            "mode": "rows",
            "pages": [1, 1],
            "rows": 2,
            "source": "md",
        }
    ]


def test_plain_bullets_and_wrapped_clauses(tmp_path: Path) -> None:
    body = "## 1. Scope\n\n- a plain bullet\n\n(a) A clause that\ncontinues here.\n"
    doc = _parse(tmp_path, body)
    bullet, clause = [b for b in doc.blocks if b.kind == "list_item"]
    assert bullet.meta == {"level": 1, "marker": "bullet", "line": bullet.meta["line"]}
    assert "clause_ref" not in bullet.meta
    assert clause.text == "(a) A clause that continues here."
    assert clause.meta["clause_ref"] == "1(a)"


def test_unnumbered_section_gives_bare_clause_refs(tmp_path: Path) -> None:
    doc = _parse(tmp_path, "## Overview\n\n(a) Something.\n")
    assert [b.meta["clause_ref"] for b in doc.blocks if b.kind == "list_item"] == ["(a)"]


def test_missing_front_matter_fields_become_warnings(tmp_path: Path) -> None:
    path = tmp_path / "bare.md"
    path.write_text("# Just A Title\n\nSome text.\n", encoding="utf-8")
    doc = parse_markdown(path)
    assert doc.title == "Just A Title"
    assert doc.doc_id == "bare"
    assert doc.scope == "real" and doc.local_only is True
    assert any("front matter missing 'doc_id'" in w for w in doc.warnings)


def test_supersedes_and_family_come_from_front_matter(tmp_path: Path) -> None:
    extra = "supersedes: acme-policy-2026-01-15\ndoc_family: acme-policy"
    doc = _parse(tmp_path, "## 1. A\n\ntext\n", doc_id="acme-policy-2026-06-01", extra=extra)
    assert doc.supersedes == "acme-policy-2026-01-15"
    assert doc.doc_family == "acme-policy"


def test_plain_strips_emphasis_only() -> None:
    assert plain('(a) **"Account"** means *the* thing_with_underscores') == (
        '(a) "Account" means the thing_with_underscores'
    )


# ---- dispatch -------------------------------------------------------------------------------
def test_parse_file_rejects_unknown_suffix(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported file type"):
        parse_file(path)


def test_parse_file_dispatches_markdown(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text(md_document(), encoding="utf-8")
    assert parse_file(path).scope == "synthetic"


# ---- clause references of numbered headings -------------------------------------------------
def test_heading_refs_follow_the_hierarchy() -> None:
    refs = HeadingRefs()
    assert refs.ref_for(2, "3. Content and Ideas") == "3"
    assert refs.ref_for(3, "A. Submitting Content") == "3.A"
    assert refs.ref_for(3, "C. Prohibited Content") == "3.C"
    assert refs.ref_for(2, "Overview") is None
    assert refs.ref_for(3, "A. Orphan") == "A"  # the unnumbered heading closed section 3
    assert refs.ref_for(3, "2.1 Dotted") == "2.1"
    assert refs.ref_for(2, "10 Tips") is None  # no dot: not numbering


def test_annotate_headings_marks_only_numbered_headings() -> None:
    def heading(text: str, level: int) -> Block:
        return Block("heading", text, [text], 1, 1, {"level": level})

    blocks = [heading("17. Termination", 2), heading("Notes", 2), heading("1. Return centers", 3)]
    annotate_headings(blocks)
    assert [b.meta.get("clause_ref") for b in blocks] == ["17", None, "1"]
