"""The `doc_families` search filter, on a tiny real index (embedded Qdrant + BM25, fake embedder).

Chunks do not store their family, so the filter resolves family names to document ids through the
corpus manifest; these tests give it a throw-away manifest instead of the real one.
"""

import json
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from rag.chunking.models import Chunk
from rag.retrieval import families
from rag.retrieval.families import (
    ManifestMissing,
    corpus_families,
    doc_ids_for_families,
    documents_in_families,
    families_by_scope,
)
from rag.retrieval.index import Index, build_index, load_index
from rag.retrieval.search import SearchFilter, bm25_search, dense_search, search
from rag.settings import RagSettings
from tests.retrieval.test_retrieval import FakeProvider, make_chunk

QUERY = "late shipment suspension"
# doc id -> (family, scope, title). Family `fam-b` has the BEST BM25 matches, so a family
# filter for `fam-a` must walk past all of them to find enough chunks. `fam-c` is padded to
# 20 chunks so no query word occurs in more than half of the corpus (BM25 would then give it a
# zero or negative weight, and the test would be about BM25 arithmetic instead of the filter).
C_CHUNKS = 20
DOCS = {
    "doc-a1": ("fam-a", "real", "Doc A1"),
    "doc-a2": ("fam-a", "real", "Doc A2"),
    "doc-b1": ("fam-b", "real", "Doc B1"),
    "doc-c1": ("fam-c", "real", "Doc C1"),
    "doc-syn": ("fam-syn", "synthetic", "Doc Syn"),
}


def _chunks() -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(doc_id: str, number: int, text: str) -> None:
        scope = DOCS[doc_id][1]
        chunk = make_chunk(f"{doc_id}-{number}", text, scope=scope)
        chunks.append(replace(chunk, doc_id=doc_id))

    for number in range(3):
        add("doc-a1", number, f"suspension notice number {number} for a late shipment record")
        add("doc-a2", number, f"shipment reminder {number} mentions suspension once")
    for number in range(C_CHUNKS):
        add("doc-c1", number, f"referral fee table row {number} for jewelry")
    for number in range(10):
        add("doc-b1", number, f"late shipment suspension late shipment suspension case {number}")
    add("doc-syn", 0, "late shipment suspension in the synthetic agreement")
    return chunks


@pytest.fixture
def manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "manifest.json"
    entries = [
        {"doc_id": doc_id, "doc_family": family, "scope": scope, "title": title}
        for doc_id, (family, scope, title) in DOCS.items()
    ]
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    monkeypatch.setattr(families, "default_manifest_path", lambda: path)
    return path


@pytest.fixture
def index(settings: RagSettings) -> Iterator[Index]:
    pytest.importorskip("qdrant_client")
    pytest.importorskip("rank_bm25")
    provider = FakeProvider()
    chunks = _chunks()
    vectors = provider.embed_documents([c.embed_text for c in chunks])
    build_index(chunks, vectors, provider.model_name, "cfg", settings)
    loaded = load_index(settings, provider.model_name)
    yield loaded
    loaded.close()


def _doc_ids(hits) -> set[str]:
    return {hit.chunk.doc_id for hit in hits}


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_filter_returns_only_the_given_families_and_still_fills_top_k(
    manifest, index: Index, settings: RagSettings, mode: str
) -> None:
    flt = SearchFilter(doc_families=("fam-a",))
    hits = search(index, FakeProvider(), QUERY, settings, mode=mode, flt=flt, top_k=4)
    assert len(hits) == 4  # fam-a has 6 chunks; the better-scoring fam-b chunks were skipped
    assert _doc_ids(hits) <= {"doc-a1", "doc-a2"}
    if mode != "dense":  # the toy embedder does not reliably rank fam-b first
        unfiltered = search(index, FakeProvider(), QUERY, settings, mode=mode, top_k=4)
        assert "doc-b1" in _doc_ids(unfiltered)  # so the filter really changed the result


def test_several_families_are_a_union(manifest, index: Index, settings: RagSettings) -> None:
    flt = SearchFilter(doc_families=frozenset({"fam-a", "fam-c"}))
    hits = search(index, FakeProvider(), QUERY, settings, mode="hybrid", flt=flt, top_k=9)
    assert _doc_ids(hits) == {"doc-a1", "doc-a2", "doc-c1"}


def test_each_leg_filters_on_its_own(manifest, index: Index, settings: RagSettings) -> None:
    flt = SearchFilter(doc_families=["fam-c"])
    dense = dense_search(index, FakeProvider(), QUERY, flt, 20)
    sparse = bm25_search(index, "referral fee jewelry", flt, 20)
    assert _doc_ids(dense) == {"doc-c1"} and len(dense) == C_CHUNKS  # every match, no others
    assert _doc_ids(sparse) == {"doc-c1"} and sparse


def test_no_family_filter_behaves_exactly_as_before(
    manifest, index: Index, settings: RagSettings
) -> None:
    for mode in ("dense", "bm25", "hybrid"):
        plain = search(index, FakeProvider(), QUERY, settings, mode=mode, top_k=5)
        explicit = search(
            index,
            FakeProvider(),
            QUERY,
            settings,
            mode=mode,
            flt=SearchFilter(doc_families=None),
            top_k=5,
        )
        assert [h.chunk.chunk_id for h in plain] == [h.chunk.chunk_id for h in explicit]
        assert [h.score for h in plain] == [h.score for h in explicit]


def test_scope_and_family_filters_combine(manifest, index: Index, settings: RagSettings) -> None:
    real_only = SearchFilter(scope="real", doc_families=["fam-syn"])
    assert search(index, FakeProvider(), QUERY, settings, mode="bm25", flt=real_only) == []
    synthetic = SearchFilter(scope="synthetic", doc_families=["fam-syn"])
    hits = search(index, FakeProvider(), QUERY, settings, mode="hybrid", flt=synthetic)
    assert _doc_ids(hits) == {"doc-syn"}


def test_bad_family_arguments_fail_loudly(manifest) -> None:
    with pytest.raises(ValueError, match="empty"):
        SearchFilter(doc_families=())
    with pytest.raises(ValueError, match="unknown document families"):
        SearchFilter(doc_families=["fam-typo"]).allowed_doc_ids  # noqa: B018 (resolves lazily)


def test_manifest_lookups(manifest) -> None:
    assert doc_ids_for_families(["fam-a"]) == {"doc-a1", "doc-a2"}
    assert [d.title for d in documents_in_families(["fam-b"])] == ["Doc B1"]
    assert corpus_families() == {"fam-a", "fam-b", "fam-c", "fam-syn"}
    assert families_by_scope()["synthetic"] == {"fam-syn"}


def test_a_missing_manifest_is_a_friendly_error(tmp_path: Path) -> None:
    with pytest.raises(ManifestMissing, match="rag.corpus manifest"):
        doc_ids_for_families(["fam-a"], tmp_path / "nope.json")


def test_a_regenerated_manifest_is_picked_up(manifest: Path) -> None:
    assert doc_ids_for_families(["fam-c"]) == {"doc-c1"}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["entries"].append(
        {"doc_id": "doc-c2", "doc_family": "fam-c", "scope": "real", "title": "Doc C2"}
    )
    manifest.write_text(json.dumps(data), encoding="utf-8")
    # make sure the modification time moves even on a coarse filesystem clock
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert doc_ids_for_families(["fam-c"]) == {"doc-c1", "doc-c2"}
