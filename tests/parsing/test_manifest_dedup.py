"""Manifest building, `is_latest` grouping, document selection and near-duplicate detection."""

import json
from pathlib import Path

import pytest

from rag.corpus.dedup import find_duplicates
from rag.corpus.manifest import (
    CorpusEntry,
    Manifest,
    build_manifest,
    mark_latest,
    select_documents,
)
from rag.parsing.models import Block, ParsedDocument
from tests.parsing.factories import SHARED_PARAGRAPH, TmpCorpus, block, good_doc, md_document

V1 = "policy__acme-policy__2026-01-15.md"
V2 = "policy__acme-policy__2026-06-01.md"
REAL = "guide__acme-real__2026-01-15.md"


def _entry(doc_id: str, family: str, **changes: object) -> CorpusEntry:
    data: dict[str, object] = {
        "doc_id": doc_id,
        "doc_family": family,
        "canonical_name": "",
        "file": f"synthetic/{doc_id}.md",
        "scope": "synthetic",
        "local_only": False,
        "doc_type": "policy",
        "title": doc_id,
        "last_updated": None,
        "version": "1.0",
        "effective_date": "2026-01-15",
        "date_confirmed": True,
        "source_url": None,
        "retrieved_on": None,
        "terms_checked": None,
        "sha256": "x",
        "size_bytes": 1,
        "pages": 1,
        "parse_status": "fresh",
        "parser_version": "1",
    }
    return CorpusEntry.from_dict({**data, **changes})


@pytest.fixture
def corpus(tmp_path: Path) -> TmpCorpus:
    made = TmpCorpus.create(tmp_path)
    made.add(V1, md_document("acme-policy-2026-01-15"))
    newer = md_document(
        "acme-policy-2026-06-01",
        version="1.1",
        effective_date="2026-06-01",
        extra="supersedes: acme-policy-2026-01-15",
    )
    made.add(V2, newer)
    made.add(REAL, md_document("acme-real-2026-01-15", doc_type="guide", synthetic=False), "real")
    made.write_sources([V1, V2, REAL])
    made.parse_all()
    return made


# ---- manifest -------------------------------------------------------------------------------
def test_manifest_has_one_entry_per_file_with_full_metadata(corpus: TmpCorpus) -> None:
    manifest, _ = build_manifest(corpus.paths)
    by_id = {e.doc_id: e for e in manifest.entries}
    ids = sorted(by_id)
    assert ids == ["acme-policy-2026-01-15", "acme-policy-2026-06-01", "acme-real-2026-01-15"]
    v2 = by_id["acme-policy-2026-06-01"]
    assert (v2.scope, v2.local_only, v2.doc_family) == ("synthetic", False, "acme-policy")
    assert (v2.version, v2.effective_date) == ("1.1", "2026-06-01")
    assert (v2.supersedes, v2.canonical_name) == ("acme-policy-2026-01-15", V2)
    assert (v2.file, v2.parse_status, v2.pages) == (f"synthetic/{V2}", "fresh", 1)
    assert len(v2.sha256) == 64 and v2.size_bytes > 0
    real = by_id["acme-real-2026-01-15"]
    assert (real.scope, real.local_only, real.terms_checked) == ("real", True, True)
    assert real.source_url == "https://example.com/x"  # a real URL is carried over from SOURCES.md
    assert real.retrieved_on == "2026-01-20"


def test_is_latest_picks_the_newest_version_per_family(corpus: TmpCorpus) -> None:
    manifest, _ = build_manifest(corpus.paths)
    latest = {e.doc_id: e.is_latest for e in manifest.entries}
    assert latest == {
        "acme-policy-2026-01-15": False,
        "acme-policy-2026-06-01": True,
        "acme-real-2026-01-15": True,
    }
    assert sorted(manifest.families()) == ["acme-policy", "acme-real"]
    assert len(manifest.families()["acme-policy"]) == 2


def test_unparsed_files_are_listed_with_missing_status(tmp_path: Path) -> None:
    unparsed = TmpCorpus.create(tmp_path)
    unparsed.add(V1, md_document("acme-policy-2026-01-15"))
    (entry,) = build_manifest(unparsed.paths)[0].entries
    assert (entry.parse_status, entry.pages, entry.parser_version) == ("missing", 0, "")
    assert (entry.doc_family, entry.doc_type, entry.canonical_name) == ("acme-policy", "policy", V1)


def test_manifest_round_trips_through_json(corpus: TmpCorpus, tmp_path: Path) -> None:
    manifest, _ = build_manifest(corpus.paths)
    target = tmp_path / "cache" / "manifest.json"
    manifest.save(target)
    assert json.loads(target.read_text("utf-8"))["manifest_version"] == 1
    assert Manifest.load(target) == manifest


def test_entry_from_dict_ignores_unknown_keys() -> None:
    data = _entry("a", "fam").to_dict() | {"added_in_the_future": 1}
    assert CorpusEntry.from_dict(data) == _entry("a", "fam")


def test_mark_latest_uses_numeric_version_order_when_dates_tie() -> None:
    entries = [_entry("d9", "fam", version="1.9"), _entry("d10", "fam", version="1.10")]
    mark_latest(entries)
    assert [e.is_latest for e in entries] == [False, True]


def test_mark_latest_falls_back_to_last_updated_and_never_picks_a_superseded_document() -> None:
    old = _entry("old", "fam", effective_date=None, last_updated="2025-01-01")
    new = _entry("new", "fam", effective_date=None, last_updated="2026-01-01")
    other = _entry("lone", "other")
    mark_latest([old, new, other])
    assert [e.is_latest for e in (old, new, other)] == [False, True, True]
    newest_but_replaced = _entry("replaced", "fam2", effective_date="2026-12-31")
    replacer = _entry("replacer", "fam2", effective_date="2026-01-01", supersedes="replaced")
    mark_latest([newest_but_replaced, replacer])
    assert newest_but_replaced.is_latest is False


def test_select_documents_filters_by_scope_type_and_latest(corpus: TmpCorpus) -> None:
    def ids(entries: list[CorpusEntry]) -> list[str]:
        return sorted(e.doc_id for e in entries)

    manifest, _ = build_manifest(corpus.paths)
    assert ids(select_documents(manifest)) == ["acme-policy-2026-06-01", "acme-real-2026-01-15"]
    assert ids(select_documents(manifest, latest_only=False)) == [
        "acme-policy-2026-01-15",
        "acme-policy-2026-06-01",
        "acme-real-2026-01-15",
    ]
    assert ids(select_documents(manifest, scope="synthetic")) == ["acme-policy-2026-06-01"]
    assert ids(select_documents(manifest, scope="real")) == ["acme-real-2026-01-15"]
    assert ids(select_documents(manifest, doc_types=["guide"])) == ["acme-real-2026-01-15"]
    assert select_documents(manifest, scope="real", doc_types=["policy"]) == []


def test_manifest_counts_duplicate_blocks_per_document(corpus: TmpCorpus) -> None:
    """All three documents share the appeals paragraph; versions of one family do not count."""
    manifest, report = build_manifest(corpus.paths)
    counts = {e.doc_id: e.duplicate_blocks for e in manifest.entries}
    assert counts == {
        "acme-policy-2026-01-15": 1,
        "acme-policy-2026-06-01": 1,
        "acme-real-2026-01-15": 1,
    }
    pairs = report.pairs()
    assert ("acme-policy-2026-01-15", "acme-policy-2026-06-01") not in pairs
    assert ("acme-policy-2026-01-15", "acme-real-2026-01-15") in pairs


# ---- dedup ----------------------------------------------------------------------------------
def _doc(doc_id: str, family: str, *texts: str) -> ParsedDocument:
    return good_doc(doc_id=doc_id, doc_family=family, blocks=[block(t) for t in texts])


def test_a_planted_duplicate_paragraph_is_flagged_in_both_documents() -> None:
    first = _doc("doc-a", "fam-a", "Unique intro for A.", SHARED_PARAGRAPH)
    second = _doc("doc-b", "fam-b", SHARED_PARAGRAPH.upper(), "Something else entirely.")
    report = find_duplicates([first, second])
    assert report.counts() == {"doc-a": 1, "doc-b": 1}
    (a, b) = report.findings
    assert (a.doc_id, a.block_index, a.matches) == ("doc-a", 1, {"doc-b": 1.0})
    assert a.words == len(SHARED_PARAGRAPH.split())
    assert (b.doc_id, b.block_index) == ("doc-b", 0)  # case and punctuation are ignored
    assert report.pairs() == {("doc-a", "doc-b"): 1, ("doc-b", "doc-a"): 1}


def test_a_lightly_edited_paragraph_still_counts_when_containment_is_high() -> None:
    edited = SHARED_PARAGRAPH + " Thank you for your patience."
    report = find_duplicates([_doc("doc-a", "a", SHARED_PARAGRAPH), _doc("doc-b", "b", edited)])
    assert "doc-a" in report.counts()


def test_a_mostly_different_paragraph_is_not_flagged() -> None:
    different = SHARED_PARAGRAPH.split(",")[0] + ", but " + "completely new words go here " * 6
    report = find_duplicates([_doc("doc-a", "a", SHARED_PARAGRAPH), _doc("doc-b", "b", different)])
    assert report.counts() == {}


def test_short_paragraphs_are_ignored() -> None:
    short = "Contact support if you disagree with this decision. " * 2  # 18 words
    assert find_duplicates([_doc("doc-a", "a", short), _doc("doc-b", "b", short)]).counts() == {}


def test_versions_of_one_family_are_not_compared() -> None:
    versions = [_doc("v1", "same", SHARED_PARAGRAPH), _doc("v2", "same", SHARED_PARAGRAPH)]
    assert find_duplicates(versions).findings == []


def test_headings_are_never_flagged() -> None:
    heading = Block("heading", SHARED_PARAGRAPH, ["x"], 1, 1, {"level": 2})
    docs = [good_doc(doc_id=f"d{i}", doc_family=f"f{i}", blocks=[heading]) for i in range(2)]
    assert find_duplicates(docs).findings == []


def test_report_is_written_as_json(tmp_path: Path) -> None:
    docs = [_doc("doc-a", "a", SHARED_PARAGRAPH), _doc("doc-b", "b", SHARED_PARAGRAPH)]
    target = tmp_path / "cache" / "dedup_report.json"
    find_duplicates(docs).save(target)
    data = json.loads(target.read_text("utf-8"))
    assert data["parameters"] == {"min_words": 25, "shingle_words": 8, "threshold": 0.9}
    assert data["documents"] == {"doc-a": 1, "doc-b": 1}
    pairs = {(p["doc_id"], p["found_in"]) for p in data["pairs"]}
    assert pairs == {("doc-a", "doc-b"), ("doc-b", "doc-a")}
