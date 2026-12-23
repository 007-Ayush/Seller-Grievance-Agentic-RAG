"""Corpus-level checks on the real corpus: clause refs, scope tags, a clean audit, dedup.

Skipped when the gitignored PDFs are not present. Parsing goes to a tmp cache, never to
`data/cache`, so running the tests cannot change what the CLI sees.
"""

import pytest

from rag.corpus.audit import audit
from rag.corpus.dedup import find_duplicates
from rag.corpus.inventory import CorpusPaths
from rag.corpus.manifest import build_manifest, select_documents
from rag.parsing import ParsedDocument
from rag.parsing.cli import process
from rag.parsing.files import list_documents
from tests.parsing.corpus_paths import corpus_present

pytestmark = pytest.mark.skipif(not corpus_present, reason="data/corpus/real/*.pdf not present")

TERMS = "terms__marketplace-terms-of-use__2024-06-03"
RETURNS = "policy__seller-fulfilled-returns__2026-08-31"
APPEAL = "guide__appeal-dispute-decision__2026-03-05"
WFS_DISPUTES = "guide__wfs-returns-reimbursement-disputes__2026-04-02"


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> CorpusPaths:
    """The real corpus and SOURCES.md, with a throw-away parse cache."""
    default = CorpusPaths.default()
    return CorpusPaths(default.root, default.sources, tmp_path_factory.mktemp("cache"))


@pytest.fixture(scope="module")
def parsed(paths: CorpusPaths) -> dict[str, ParsedDocument]:
    files = [p for folder in ("real", "synthetic") for p in list_documents(paths.root / folder)]
    return {r.doc.doc_id: r.doc for r in process(files, paths.parsed_dir)}


def _refs(doc: ParsedDocument) -> list[str]:
    return [b.meta["clause_ref"] for b in doc.blocks if "clause_ref" in b.meta]


def test_terms_of_use_headings_carry_clause_refs(parsed: dict[str, ParsedDocument]) -> None:
    refs = _refs(parsed[TERMS])
    assert {"1", "3", "3.A", "3.B", "3.C"} <= set(refs)


def test_returns_policy_numbered_sections_carry_clause_refs(
    parsed: dict[str, ParsedDocument],
) -> None:
    assert _refs(parsed[RETURNS])[:5] == ["1", "2", "3", "4", "5"]


def test_scope_tags_follow_the_folder(parsed: dict[str, ParsedDocument]) -> None:
    real = [d for d in parsed.values() if d.scope == "real"]
    synthetic = [d for d in parsed.values() if d.scope == "synthetic"]
    assert len(real) >= 25 and len(synthetic) >= 1
    assert all(d.local_only for d in real)
    assert not any(d.local_only for d in synthetic)
    assert all(len(d.source_sha256) == 64 and d.doc_family and d.version for d in parsed.values())


def test_real_documents_use_their_last_updated_date_as_version(
    parsed: dict[str, ParsedDocument],
) -> None:
    for doc in parsed.values():
        if doc.scope == "real" and doc.last_updated:
            assert (doc.version, doc.effective_date) == (doc.last_updated, doc.last_updated)


def test_audit_of_the_real_corpus_has_no_errors_after_sync_sources(
    paths: CorpusPaths, parsed: dict[str, ParsedDocument]
) -> None:
    report = audit(paths)
    errors = [f"{f.code}: {f.subject}" for f in report.findings if f.level == "ERROR"]
    assert errors == []
    assert report.exit_code == 0


def test_manifest_supports_a_synthetic_only_demo_mode(
    paths: CorpusPaths, parsed: dict[str, ParsedDocument]
) -> None:
    manifest, _ = build_manifest(paths)
    demo = select_documents(manifest, scope="synthetic")
    assert demo and all(not e.local_only for e in demo)
    assert all(e.local_only for e in select_documents(manifest, scope="real"))
    assert len({e.doc_id for e in manifest.entries}) == len(manifest.entries)


def test_dispute_appeal_text_is_shared_with_the_wfs_returns_guide(
    parsed: dict[str, ParsedDocument],
) -> None:
    """Containment is one-way: the appeal's blocks sit inside the bigger WFS guide's text."""
    pairs = find_duplicates(list(parsed.values())).pairs()
    assert pairs[(APPEAL, WFS_DISPUTES)] >= 1
