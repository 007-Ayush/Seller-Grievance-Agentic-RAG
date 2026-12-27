"""Retrieval: RRF, tokenizer, embedding cache, and one embedded-Qdrant round trip with a fake
bag-of-words embedder (so no model download and no network)."""

import hashlib
import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag.chunking.models import Chunk
from rag.embedding.cache import CachedEmbedder, EmbeddingCache
from rag.retrieval.index import Index, IndexMismatch, build_index, load_index, tokenize
from rag.retrieval.search import Hit, SearchFilter, rrf_fuse, search
from rag.settings import RagSettings


def make_chunk(
    chunk_id: str, text: str, scope: str = "real", weight: float = 1.0, group: str | None = None
) -> Chunk:
    title = f"Title {chunk_id}"
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        doc_title=title,
        doc_type="policy",
        scope=scope,
        source_url=None,
        version="1",
        last_updated="2026-01-01",
        effective_date=None,
        section_path=["1. Scope"],
        clause_ref="1(a)",
        parent_id=f"{chunk_id}:s",
        page_start=1,
        page_end=1,
        kind="clause",
        text=text,
        embed_text=f"{title} > 1. Scope\n{text}",
        token_count=10,
        content_hash=chunk_id,
        boilerplate=group is not None,
        weight=weight,
        dedup_group=group,
    )


class FakeProvider:
    """Hashed bag-of-words vectors: deterministic and (roughly) lexical."""

    model_name = "fake-bow"
    dim = 32

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in tokenize(text):
            vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


CHUNKS = [
    make_chunk("real-a", "Sellers with a late shipment rate above 4% face account suspension."),
    make_chunk("real-b", "The referral fee for jewelry is 20 percent of the sales price."),
    make_chunk("real-dup-1", "Contact support using the case form.", weight=0.5, group="dup-1"),
    make_chunk("real-dup-2", "Contact support using the case form.", weight=0.5, group="dup-1"),
    make_chunk("syn-a", "Acme suspension for late shipment follows the cure period.", "synthetic"),
    make_chunk("syn-b", "Acme referral fee schedule lists 15 percent for books.", "synthetic"),
]


@pytest.fixture
def index(settings: RagSettings) -> Iterator[Index]:
    pytest.importorskip("qdrant_client")
    pytest.importorskip("rank_bm25")
    provider = FakeProvider()
    vectors = provider.embed_documents([c.embed_text for c in CHUNKS])
    build_index(CHUNKS, vectors, provider.model_name, "cfg", settings)
    loaded = load_index(settings, provider.model_name)
    yield loaded
    loaded.close()


def test_rrf_fuse_orders_by_summed_reciprocal_rank() -> None:
    a, b, c = (make_chunk(x, x) for x in "abc")
    first = [Hit(a, 9.0, 1, "dense"), Hit(b, 8.0, 2, "dense"), Hit(c, 7.0, 3, "dense")]
    second = [Hit(c, 5.0, 1, "bm25"), Hit(a, 4.0, 2, "bm25")]
    fused = rrf_fuse([first, second], k=60)
    assert [h.chunk.chunk_id for h in fused] == ["a", "c", "b"]
    assert [h.rank for h in fused] == [1, 2, 3]
    assert {h.source for h in fused} == {"hybrid"}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)


def test_tokenizer_keeps_clause_refs_and_numbers() -> None:
    tokens = tokenize("Under Section 6(c) the fee is 15% within 45 days, see 3.c and 11(a)(ii).")
    assert {"6(c)", "15", "45", "3.c", "11(a)(ii)", "fee", "days"} <= set(tokens)
    assert "the" not in tokens
    assert tokenize("late shipments") == ["late", "shipment"]


def test_embedding_cache_only_embeds_new_texts(tmp_path: Path) -> None:
    provider = FakeProvider()
    cached = CachedEmbedder(provider, EmbeddingCache(tmp_path / "e.sqlite3"))
    first = cached.embed_documents(["alpha fee", "beta fee"])
    second = cached.embed_documents(["beta fee", "gamma fee"])
    cached.close()
    assert provider.calls == [["alpha fee", "beta fee"], ["gamma fee"]]
    assert (cached.hits, cached.computed) == (1, 3)
    assert second[0] == pytest.approx(first[1], rel=1e-6)  # float32 round trip


def test_search_never_mixes_scopes_and_collapses_duplicate_groups(
    index: Index, settings: RagSettings
) -> None:
    provider = FakeProvider()
    query = "late shipment suspension"

    def run(text: str, scope: str, mode: str = "hybrid", top_k: int = 5) -> list[Hit]:
        flt = SearchFilter(scope)
        return search(index, provider, text, settings, mode=mode, flt=flt, top_k=top_k)

    for mode in ("hybrid", "dense", "bm25"):
        real = run(query, "real", mode)
        assert real and {h.chunk.scope for h in real} == {"real"}
        synthetic = run(query, "synthetic", mode)
        assert synthetic and {h.chunk.scope for h in synthetic} == {"synthetic"}
    assert run(query, "real")[0].chunk.chunk_id == "real-a"
    both = run(query, "all", top_k=6)
    assert {h.chunk.scope for h in both} == {"real", "synthetic"}
    hits = run("contact support case form", "real", top_k=10)
    assert [h.chunk.dedup_group for h in hits].count("dup-1") == 1


def test_an_index_built_with_another_model_is_refused(index: Index, settings: RagSettings) -> None:
    with pytest.raises(IndexMismatch):
        load_index(settings, expected_model="some-other-model")
