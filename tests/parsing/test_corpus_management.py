"""SOURCES.md parsing/sync, the audit and cache cleanup, on throw-away corpora."""

import json
from pathlib import Path

import pytest

from rag.corpus.audit import AuditReport, Finding, audit
from rag.corpus.inventory import clean_cache
from rag.corpus.sources import (
    HEADER,
    SEPARATOR,
    append_rows,
    is_placeholder,
    parse_sources,
    read_sources,
    sync_sources,
)
from tests.parsing.factories import TmpCorpus, md_document

CANONICAL = "policy__acme-policy__2026-01-15.md"
EXAMPLE_ROW = (
    "| *Example (delete me): `agreement__example-seller-agreement__2026-01-15.pdf`* "
    "| *Example* | *agreement* | *https://example.com/a.pdf* | *2026-01-20* | *v1* | *Y* | *x* |"
)
EXAMPLE_ONLY = f"# Sources\n\nIntro text.\n\n{HEADER}\n{SEPARATOR}\n{EXAMPLE_ROW}\n"


def _codes(report: AuditReport, level: str) -> set[str]:
    return {f.code for f in report.findings if f.level == level}


def _findings(report: AuditReport, code: str) -> list[Finding]:
    return [f for f in report.findings if f.code == code]


@pytest.fixture
def corpus(tmp_path: Path) -> TmpCorpus:
    return TmpCorpus.create(tmp_path)


# ---- SOURCES.md reading ---------------------------------------------------------------------
@pytest.mark.parametrize("value", ["", "  ", "TODO", "todo", "*TBD*", "n/a", "n/a (synthetic)"])
def test_placeholders(value: str) -> None:
    assert is_placeholder(value)


def test_real_values_are_not_placeholders() -> None:
    assert not is_placeholder("https://example.com/x")
    assert not is_placeholder("2026-01-20")


def test_parse_sources_reads_rows_robustly() -> None:
    text = (
        "# S\n\n"
        "|File|Title|doc_type|Source URL|Retrieved on|Version|Terms checked|Notes|\n"
        "|:--|---|---|---|---|---|---|---|\n"
        "| `a b.pdf` | Title \\| pipe | policy | https://x.test | 2026-01-01 | v1 | y | note |\n"
        "| c.pdf | C | guide | TODO |\n"
        "\nTrailing prose.\n"
    )
    table = parse_sources(text)
    first, second = table.rows
    assert (first.file, first.title, first.terms_ok) == ("a b.pdf", "Title | pipe", True)
    assert (second.file, second.has_url, second.terms_ok) == ("c.pdf", False, False)
    assert second.notes == ""
    assert table.last_row_line == 5


def test_example_row_is_recognised_and_never_matches_a_file() -> None:
    table = parse_sources(EXAMPLE_ONLY)
    assert table.rows[0].is_example
    assert table.by_file() == {}


# ---- sync-sources ---------------------------------------------------------------------------
def test_sync_appends_after_the_example_row_and_is_idempotent(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.paths.sources.write_text(EXAMPLE_ONLY, encoding="utf-8")
    assert sync_sources(corpus.paths) == [CANONICAL]
    after_first = corpus.paths.sources.read_text(encoding="utf-8")
    assert after_first.startswith(EXAMPLE_ONLY)  # append-only: nothing before was touched
    rows = read_sources(corpus.paths.sources).by_file()
    assert rows[CANONICAL].version == "v1.0, effective 2026-01-15"
    assert (rows[CANONICAL].source_url, rows[CANONICAL].terms_checked) == ("n/a", "n/a")
    assert sync_sources(corpus.paths) == []
    assert corpus.paths.sources.read_text(encoding="utf-8") == after_first


def test_sync_skeleton_for_a_real_file_has_todo_and_n(corpus: TmpCorpus) -> None:
    text = md_document(doc_id="acme-real-2026-01-15", synthetic=False)
    corpus.add("policy__acme-real__2026-01-15.md", text, folder="real")
    corpus.paths.sources.write_text(EXAMPLE_ONLY, encoding="utf-8")
    sync_sources(corpus.paths)
    row = read_sources(corpus.paths.sources).by_file()["policy__acme-real__2026-01-15.md"]
    assert (row.source_url, row.retrieved_on, row.terms_checked) == ("TODO", "TODO", "N")
    assert row.notes == "" and row.version.startswith("last updated 2026-01-15")


def test_sync_never_edits_existing_rows_and_inserts_inside_the_table(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.add("policy__acme-other__2026-01-15.md", md_document("acme-other-2026-01-15"))
    hand_written = (
        "| policy__acme-other__2026-01-15.md | My title | policy | https://mine "
        "| 2026 | v9 | Y | hi |"
    )
    original = EXAMPLE_ONLY.rstrip("\n") + f"\n{hand_written}\n\n## After the table\n\nProse.\n"
    corpus.paths.sources.write_text(original, encoding="utf-8")
    assert sync_sources(corpus.paths) == [CANONICAL]
    new = corpus.paths.sources.read_text(encoding="utf-8")
    assert hand_written + "\n" in new
    assert new.index(CANONICAL) < new.index("## After the table")  # inside the table
    assert new.endswith("\n\n## After the table\n\nProse.\n")
    assert new.count("\n") == original.count("\n") + 1


def test_sync_creates_a_table_when_there_is_none(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.paths.sources.write_text("# Sources\n", encoding="utf-8")
    sync_sources(corpus.paths)
    assert list(read_sources(corpus.paths.sources).by_file()) == [CANONICAL]


def test_sync_dry_run_writes_nothing(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.paths.sources.write_text(EXAMPLE_ONLY, encoding="utf-8")
    assert sync_sources(corpus.paths, write=False) == [CANONICAL]
    assert corpus.paths.sources.read_text(encoding="utf-8") == EXAMPLE_ONLY


def test_append_rows_without_rows_returns_text_unchanged() -> None:
    assert append_rows(EXAMPLE_ONLY, parse_sources(EXAMPLE_ONLY), []) == EXAMPLE_ONLY


# ---- audit ----------------------------------------------------------------------------------
def test_a_clean_corpus_has_no_findings_above_info(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.write_sources([CANONICAL])
    corpus.parse_all()
    report = audit(corpus.paths)
    assert report.exit_code == 0
    assert _codes(report, "ERROR") == set() and _codes(report, "WARN") == set()


def test_non_canonical_name_is_a_warning_with_a_suggestion(corpus: TmpCorpus) -> None:
    corpus.add("Acme Policy (final).md", md_document())
    corpus.write_sources(["Acme Policy (final).md"])
    report = audit(corpus.paths)
    (finding,) = _findings(report, "non-canonical-name")
    assert finding.level == "WARN" and CANONICAL in finding.message
    assert report.exit_code == 0  # a naming problem alone never fails the audit


def test_same_bytes_under_two_names_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.add("policy__acme-copy__2026-01-15.md", md_document())
    corpus.write_sources([CANONICAL, "policy__acme-copy__2026-01-15.md"])
    report = audit(corpus.paths)
    assert len(_findings(report, "duplicate-file")) == 2
    assert len(_findings(report, "doc-id-collision")) == 2  # they also share a doc_id
    assert report.exit_code == 1


def test_doc_id_collision_without_identical_bytes(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.add("policy__acme-twin__2026-01-15.md", md_document(title="A different title"))
    corpus.write_sources([CANONICAL, "policy__acme-twin__2026-01-15.md"])
    report = audit(corpus.paths)
    assert _findings(report, "duplicate-file") == []
    assert len(_findings(report, "doc-id-collision")) == 2


def test_file_without_a_sources_row_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.write_sources([])
    report = audit(corpus.paths)
    subjects = [f.subject for f in _findings(report, "sources-row-missing")]
    assert subjects == [f"synthetic/{CANONICAL}"]
    assert report.exit_code == 1


def test_missing_sources_file_is_reported_per_document(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    assert "sources-row-missing" in _codes(audit(corpus.paths), "ERROR")


def test_real_file_in_the_synthetic_folder_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add("WFS Fees.pdf", b"%PDF-1.4 not really", folder="synthetic")
    corpus.write_sources(["WFS Fees.pdf"])
    findings = _findings(audit(corpus.paths), "scope-mismatch")
    assert [f.message for f in findings] == ["real document sits in the synthetic/ folder"]


def test_synthetic_file_in_the_real_folder_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document(), folder="real")
    corpus.write_sources([CANONICAL])
    findings = _findings(audit(corpus.paths), "scope-mismatch")
    assert [f.message for f in findings] == ["synthetic document sits in the real/ folder"]


def test_unregistered_pdf_is_an_unknown_doc(corpus: TmpCorpus) -> None:
    corpus.add("Mystery Policy.pdf", b"%PDF-1.4 mystery", folder="real")
    corpus.write_sources(["Mystery Policy.pdf"])
    assert [f.subject for f in _findings(audit(corpus.paths), "unknown-doc")] == [
        "real/Mystery Policy.pdf"
    ]


def test_unsupported_suffix_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add("notes.txt", "hello", folder="real")
    assert "unsupported-file-type" in _codes(audit(corpus.paths), "ERROR")


def test_synthetic_document_without_front_matter_fields_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add("bare.md", "---\ntitle: Only a title\nsynthetic: true\n---\n\nText.\n")
    corpus.write_sources(["bare.md"])
    (finding,) = _findings(audit(corpus.paths), "front-matter-fields")
    assert finding.level == "ERROR"
    for name in ("doc_id", "doc_type", "version", "effective_date"):
        assert name in finding.message
    assert "title" not in finding.message


def test_unreadable_front_matter_is_an_error(corpus: TmpCorpus) -> None:
    corpus.add("broken.md", "---\ntitle: never closed\n")
    assert "front-matter" in _codes(audit(corpus.paths), "ERROR")


def test_todo_url_and_unchecked_terms_are_warnings_for_real_documents(corpus: TmpCorpus) -> None:
    corpus.add("WFS Fees.pdf", b"%PDF-1.4 not really", folder="real")
    corpus.write_sources(["WFS Fees.pdf"], url="TODO", terms="N")
    report = audit(corpus.paths)
    assert _codes(report, "WARN") == {"source-url-todo", "terms-unchecked"}
    assert _findings(report, "source-url-todo")[0].subject == "real/WFS Fees.pdf"
    assert report.exit_code == 0


def test_stale_cache_output_is_a_warning(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.write_sources([CANONICAL])
    corpus.parse_all()
    ghost = json.loads((corpus.paths.parsed_dir / "acme-policy-2026-01-15.json").read_text("utf-8"))
    ghost.update(doc_id="ghost-doc", source_file="ghost.md")
    (corpus.paths.parsed_dir / "ghost-doc.json").write_text(json.dumps(ghost), encoding="utf-8")
    report = audit(corpus.paths)
    assert [f.subject for f in _findings(report, "stale-cache-output")] == ["ghost-doc"]
    assert report.exit_code == 0


def test_source_changed_since_parse_is_an_error(corpus: TmpCorpus) -> None:
    path = corpus.add(CANONICAL, md_document())
    corpus.write_sources([CANONICAL])
    corpus.parse_all()
    path.write_text(md_document(title="Edited after parsing"), encoding="utf-8")
    report = audit(corpus.paths)
    assert [f.level for f in _findings(report, "cache-source-changed")] == ["ERROR"]
    assert report.exit_code == 1


def test_old_parser_output_is_a_warning_and_unparsed_is_info(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.write_sources([CANONICAL])
    assert _codes(audit(corpus.paths), "INFO") == {"not-parsed"}
    corpus.parse_all()
    cached = corpus.paths.parsed_dir / "acme-policy-2026-01-15.json"
    data = json.loads(cached.read_text("utf-8"))
    cached.write_text(json.dumps({**data, "parser_version": "0.0.1"}), encoding="utf-8")
    assert _codes(audit(corpus.paths), "WARN") == {"cache-outdated"}


def test_real_document_that_is_not_local_only_is_an_error(corpus: TmpCorpus) -> None:
    text = md_document(doc_id="acme-real-2026-01-15", synthetic=False)
    name = "policy__acme-real__2026-01-15.md"
    corpus.add(name, text, folder="real")
    corpus.write_sources([name])
    corpus.parse_all()
    cached = corpus.paths.parsed_dir / "acme-real-2026-01-15.json"
    data = json.loads(cached.read_text("utf-8"))
    cached.write_text(json.dumps({**data, "local_only": False}), encoding="utf-8")
    assert "local-only-violation" in _codes(audit(corpus.paths), "ERROR")


def test_sources_row_without_a_file_is_info(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.write_sources([CANONICAL, "removed.pdf"])
    subjects = [f.subject for f in _findings(audit(corpus.paths), "sources-row-orphan")]
    assert subjects == ["removed.pdf"]


def test_report_render_groups_by_code_and_truncates(corpus: TmpCorpus) -> None:
    for number in range(6):
        corpus.add(f"note{number}.txt", "x", folder="real")
    report = audit(corpus.paths)
    short, full = report.render(), report.render(verbose=True)
    assert "ERROR unsupported-file-type (6)" in short and "2 more (use --verbose)" in short
    assert "more (use --verbose)" not in full
    assert "Summary: 6 error(s)" in short


# ---- clean ----------------------------------------------------------------------------------
def _plant_ghost(corpus: TmpCorpus, doc_id: str, source_file: str, **changes: object) -> list[Path]:
    template = corpus.paths.parsed_dir / "acme-policy-2026-01-15.json"
    data = {**json.loads(template.read_text("utf-8")), **changes}
    data.update(doc_id=doc_id, source_file=source_file)
    json_path = corpus.paths.parsed_dir / f"{doc_id}.json"
    md_path = corpus.paths.parsed_dir / f"{doc_id}.md"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    md_path.write_text("# ghost\n", encoding="utf-8")
    return [json_path, md_path]


def test_clean_dry_run_lists_but_deletes_nothing(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.parse_all()
    ghosts = _plant_ghost(corpus, "ghost-doc", "gone.md")
    listed = clean_cache(corpus.paths)
    assert sorted(listed) == sorted(ghosts)
    assert all(p.exists() for p in ghosts)
    assert (corpus.paths.parsed_dir / "acme-policy-2026-01-15.json").exists()


def test_clean_yes_deletes_only_orphans(corpus: TmpCorpus) -> None:
    corpus.add(CANONICAL, md_document())
    corpus.parse_all()
    ghosts = _plant_ghost(corpus, "ghost-doc", "gone.md")
    assert sorted(clean_cache(corpus.paths, delete=True)) == sorted(ghosts)
    assert not any(p.exists() for p in ghosts)
    assert (corpus.paths.parsed_dir / "acme-policy-2026-01-15.json").exists()
    assert clean_cache(corpus.paths) == []


def test_clean_catches_the_output_a_renamed_doc_id_left_behind(corpus: TmpCorpus) -> None:
    """The old `policy__wfs-returns-overview__*` case: same source file, new doc_id."""
    corpus.add(CANONICAL, md_document())
    corpus.parse_all()
    old = _plant_ghost(corpus, "old-doc-id", CANONICAL, source_sha256="", schema_version=0)
    assert sorted(clean_cache(corpus.paths)) == sorted(old)
