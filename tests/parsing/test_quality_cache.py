"""Quality gates, the parse cache and the schema fields of `ParsedDocument`."""

import json
from pathlib import Path

import pytest

from rag.parsing import PARSER_VERSION, SCHEMA_VERSION, ParsedDocument
from rag.parsing.cache import CACHED, PARSED, load_cache
from rag.parsing.cli import main, process
from rag.parsing.models import Block
from rag.parsing.quality import check_document, check_documents
from tests.parsing.factories import block, good_doc, md_document


# ---- schema ---------------------------------------------------------------------------------
def test_new_documents_carry_versions_and_scope_defaults() -> None:
    doc = good_doc()
    assert (doc.schema_version, doc.parser_version) == (SCHEMA_VERSION, PARSER_VERSION)
    assert (doc.scope, doc.local_only) == ("real", True)
    assert doc.supersedes is None and doc.source_url is None


def test_from_dict_of_an_old_payload_fills_defaults() -> None:
    old = {
        "source_file": "a.pdf",
        "title": "A",
        "doc_type": "guide",
        "doc_id": "guide__a__2026-01-01",
        "last_updated": "2026-01-01",
        "version_label": None,
    }
    doc = ParsedDocument.from_dict(old)
    assert doc.schema_version == 0  # predates versioning, so the cache treats it as stale
    assert (doc.parser_version, doc.source_sha256, doc.doc_family, doc.version) == ("", "", "", "")
    assert (doc.scope, doc.local_only, doc.effective_date) == ("real", True, None)


def test_from_dict_infers_local_only_from_a_synthetic_scope() -> None:
    data = good_doc(scope="synthetic", local_only=False).to_dict()
    del data["local_only"]
    assert ParsedDocument.from_dict(data).local_only is False


def test_unknown_scope_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown scope"):
        good_doc(scope="imaginary")


def test_pdf_parser_fills_the_new_fields(chrome_doc: ParsedDocument) -> None:
    assert len(chrome_doc.source_sha256) == 64
    assert (chrome_doc.scope, chrome_doc.local_only) == ("real", True)
    assert chrome_doc.doc_family == "chrome"  # unregistered file: family is the slug
    assert chrome_doc.version == (chrome_doc.last_updated or "undated")
    assert chrome_doc.effective_date == chrome_doc.last_updated


# ---- quality gates --------------------------------------------------------------------------
def test_a_good_document_passes_every_gate() -> None:
    report = check_document(good_doc())
    assert (report.errors, report.warnings, report.status) == ([], [], "ok")


def test_missing_title_is_an_error() -> None:
    assert "title missing" in check_document(good_doc(title=" ")).errors
    fallback = good_doc(warnings=["no title found; used the filename"])
    assert "title missing" in check_document(fallback).errors


def test_too_few_blocks_is_an_error() -> None:
    report = check_document(good_doc(blocks=[block("one"), block("two")]))
    assert any("2 blocks" in e for e in report.errors)
    assert report.status == "FAIL"


@pytest.mark.parametrize("word", ["Sign In", "Bookmark", "Reading time", "Walmart Digital Museum"])
def test_chrome_leftovers_are_an_error(word: str) -> None:
    blocks = [block(f"Paragraph {i}") for i in range(5)] + [block(f"{word} to continue")]
    errors = check_document(good_doc(blocks=blocks)).errors
    assert any(word in e for e in errors)


def test_guide_without_last_updated_is_a_warning() -> None:
    report = check_document(good_doc(last_updated=None))
    assert report.warnings == ["no last_updated date"] and report.errors == []


def test_terms_of_use_is_exempt_from_the_last_updated_warning() -> None:
    doc = good_doc(source_file="WalmartMarketplace_TermsofUse.pdf", last_updated=None)
    assert check_document(doc).warnings == []


def test_synthetic_documents_are_not_held_to_the_learn_guide_rule() -> None:
    doc = good_doc(scope="synthetic", local_only=False, last_updated=None)
    assert check_document(doc).warnings == []


def test_table_with_fewer_than_two_rows_is_a_warning() -> None:
    tables = [{"id": 0, "title": "Fees", "rows": 1}, {"id": 1, "title": "Ok", "rows": 3}]
    warnings = check_document(good_doc(tables=tables)).warnings
    assert len(warnings) == 1 and "Fees" in warnings[0]


def test_empty_faq_answer_is_a_warning() -> None:
    blocks = [block(f"Paragraph {i}") for i in range(5)]
    blocks.append(Block("faq_question", "Why?", ["FAQ"], 1, 1, {"faq_id": 1, "empty_answer": True}))
    assert any("empty answer" in w for w in check_document(good_doc(blocks=blocks)).warnings)


def test_a_block_over_1200_words_is_a_warning() -> None:
    blocks = [block(f"Paragraph {i}") for i in range(5)] + [block("word " * 1201)]
    warnings = check_document(good_doc(blocks=blocks)).warnings
    assert any("over 1200 words" in w for w in warnings)
    assert check_document(good_doc(blocks=[*blocks[:5], block("word " * 1200)])).warnings == []


def test_duplicate_doc_id_is_an_error_on_both_documents() -> None:
    first, second = good_doc(source_file="a.pdf"), good_doc(source_file="b.pdf")
    reports = check_documents([first, second, good_doc(doc_id="guide__other__2026-01-01")])
    assert all("duplicate doc_id" in r.errors[0] for r in reports[:2])
    assert reports[2].errors == []


# ---- parse cache ----------------------------------------------------------------------------
def _write(tmp_path: Path, text: str | None = None) -> Path:
    path = tmp_path / "synthetic" / "policy__acme-policy__2026-01-15.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text or md_document(), encoding="utf-8")
    return path


def test_second_run_uses_the_cache_and_force_reparses(tmp_path: Path) -> None:
    path, out = _write(tmp_path), tmp_path / "out"
    assert [r.status for r in process([path], out)] == [PARSED]
    assert [r.status for r in process([path], out)] == [CACHED]
    assert [r.status for r in process([path], out, force=True)] == [PARSED]
    names = sorted(p.name for p in out.iterdir())
    assert names == ["acme-policy-2026-01-15.json", "acme-policy-2026-01-15.md"]


def test_cached_document_equals_the_parsed_one(tmp_path: Path) -> None:
    path, out = _write(tmp_path), tmp_path / "out"
    parsed = process([path], out)[0].doc
    assert process([path], out)[0].doc == parsed


def test_changed_source_is_reparsed(tmp_path: Path) -> None:
    path, out = _write(tmp_path), tmp_path / "out"
    process([path], out)
    _write(tmp_path, md_document(title="Acme Policy Renamed"))
    result = process([path], out)[0]
    assert (result.status, result.doc.title) == (PARSED, "Acme Policy Renamed")


@pytest.mark.parametrize(
    ("field", "value"), [("parser_version", "0.0.1"), ("schema_version", SCHEMA_VERSION - 1)]
)
def test_old_parser_or_schema_version_invalidates_the_cache(
    tmp_path: Path, field: str, value: object
) -> None:
    path, out = _write(tmp_path), tmp_path / "out"
    process([path], out)
    cached = out / "acme-policy-2026-01-15.json"
    data = json.loads(cached.read_text(encoding="utf-8"))
    cached.write_text(json.dumps({**data, field: value}), encoding="utf-8")
    assert [r.status for r in process([path], out)] == [PARSED]
    assert load_cache(out)[0].parser_version == PARSER_VERSION


def test_cli_prints_cache_and_gate_columns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path)
    argv = ["--src", str(tmp_path / "synthetic"), "--out", str(tmp_path / "out")]
    assert main(argv) == 0
    assert main(argv) == 0
    output = capsys.readouterr().out
    assert "parsed" in output and "cached" in output and "ok" in output
    assert "1 documents: 0 parsed, 1 cached" in output
    assert main([*argv, "--force"]) == 0


def test_cli_exits_non_zero_when_a_gate_fails(tmp_path: Path) -> None:
    _write(tmp_path, md_document(body="## 1. Tiny\n\nToo short.\n"))
    argv = ["--src", str(tmp_path / "synthetic"), "--out", str(tmp_path / "out")]
    assert main(argv) == 1


def test_cli_without_documents_exits_non_zero(tmp_path: Path) -> None:
    assert main(["--src", str(tmp_path / "nothing"), "--out", str(tmp_path / "out")]) == 1
