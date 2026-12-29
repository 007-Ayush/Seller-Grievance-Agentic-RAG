"""Dense, BM25 and hybrid (RRF) retrieval over a loaded `Index`.

Every search function returns ranked `Hit`s. `scope` filters are applied inside each retriever, so
real and synthetic documents are never mixed unless the caller asks for `all`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rag.chunking.models import Chunk
from rag.embedding.base import EmbeddingProvider
from rag.retrieval.hit import Hit
from rag.retrieval.index import (
    COLLECTION,
    COLLECTION_FIXED,
    Index,
    IndexNotBuilt,
    qdrant_modules,
    tokenize,
)
from rag.retrieval.siblings import expand_siblings
from rag.settings import RagSettings

Mode = Literal["dense", "bm25", "hybrid", "basic"]
SCOPES = ("real", "synthetic", "all")


@dataclass(frozen=True)
class SearchFilter:
    scope: str = "real"
    doc_type: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {self.scope!r}")

    def allows(self, chunk: Chunk) -> bool:
        if self.scope != "all" and chunk.scope != self.scope:
            return False
        return self.doc_type is None or chunk.doc_type == self.doc_type


def dense_search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    n: int,
    collection: str = COLLECTION,
) -> list[Hit]:
    """Top `n` chunks of `collection` by cosine similarity (Qdrant filters by payload)."""
    _, models = qdrant_modules()
    conditions = []
    if flt.scope != "all":
        conditions.append(
            models.FieldCondition(key="scope", match=models.MatchValue(value=flt.scope))
        )
    if flt.doc_type:
        conditions.append(
            models.FieldCondition(key="doc_type", match=models.MatchValue(value=flt.doc_type))
        )
    response = index.client().query_points(
        collection_name=collection,
        query=provider.embed_query(query),
        query_filter=models.Filter(must=conditions) if conditions else None,
        limit=n,
        with_payload=True,
    )
    return [
        Hit(Chunk.from_dict(point.payload), float(point.score), rank, "dense")
        for rank, point in enumerate(response.points, start=1)
    ]


def bm25_search(index: Index, query: str, flt: SearchFilter, n: int) -> list[Hit]:
    """Top `n` chunks by BM25 score; the filter is applied while walking the full ranking."""
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = [float(s) for s in index.bm25.get_scores(tokens)]
    hits: list[Hit] = []
    for i in sorted(range(len(scores)), key=lambda j: (-scores[j], j)):
        if scores[i] <= 0 or len(hits) == n:
            break
        if flt.allows(index.chunks[i]):
            hits.append(Hit(index.chunks[i], scores[i], len(hits) + 1, "bm25"))
    return hits


def rrf_fuse(rankings: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score(chunk) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for position, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)
            chunks.setdefault(chunk_id, hit.chunk)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [Hit(chunks[cid], scores[cid], rank, "hybrid") for rank, cid in enumerate(ordered, 1)]


def finalise(hits: Sequence[Hit], top_k: int) -> list[Hit]:
    """Apply chunk weights, keep only the best hit per dedup_group, return the top `top_k`."""
    weighted = sorted(
        ((h.score * h.chunk.weight, h) for h in hits),
        key=lambda pair: (-pair[0], pair[1].chunk.chunk_id),
    )
    seen_groups: set[str] = set()
    final: list[Hit] = []
    for score, hit in weighted:
        group = hit.chunk.dedup_group
        if group is not None:
            if group in seen_groups:
                continue
            seen_groups.add(group)
        final.append(Hit(hit.chunk, score, len(final) + 1, hit.source))
        if len(final) == top_k:
            break
    return final


def hybrid_search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    settings: RagSettings,
    top_k: int = 5,
    expand: bool | None = None,
    procedure_first: bool = False,
) -> list[Hit]:
    """Dense + BM25 candidates fused with RRF, weighted, de-duplicated, then step-expanded.

    `expand` (default: `settings.expand_siblings`) groups each retrieved numbered procedure into one
    block (intro, then Step 1, 2, 3...), adding the steps that were not retrieved, so the result
    can be longer than `top_k`. `procedure_first` moves the best block to the front. Turning
    `expand` off turns both off.
    """
    dense = dense_search(index, provider, query, flt, settings.dense_top_n)
    sparse = bm25_search(index, query, flt, settings.bm25_top_n)
    hits = finalise(rrf_fuse([dense, sparse], settings.rrf_k), top_k)
    if settings.expand_siblings if expand is None else expand:
        hits = expand_siblings(
            hits,
            index.siblings,
            top_n=settings.expand_top_n,
            max_added=settings.expand_max,
            max_tokens=settings.expand_max_tokens,
            procedure_first=procedure_first,
        )
    return hits


def basic_search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    top_k: int = 5,
) -> list[Hit]:
    """Version A: dense top-k over the fixed-size chunks (no BM25, no weights, no dedup)."""
    if not index.info.fixed_collection:
        raise IndexNotBuilt(
            "no fixed-size chunk collection yet: run `uv run python -m rag.ingest`"
        )
    return dense_search(index, provider, query, flt, top_k, collection=COLLECTION_FIXED)


def search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    settings: RagSettings,
    *,
    mode: Mode = "hybrid",
    flt: SearchFilter | None = None,
    top_k: int = 5,
    expand: bool | None = None,
    procedure_first: bool = False,
) -> list[Hit]:
    """Run one retrieval mode; weights and dedup_group collapsing apply to every mode.

    `expand` and `procedure_first` only matter for hybrid (see `hybrid_search`); basic is the
    unchanged baseline.
    """
    flt = flt or SearchFilter()
    if mode == "basic":
        return basic_search(index, provider, query, flt, top_k)
    if mode == "hybrid":
        return hybrid_search(
            index, provider, query, flt, settings, top_k, expand, procedure_first
        )
    if mode == "dense":
        return finalise(dense_search(index, provider, query, flt, settings.dense_top_n), top_k)
    return finalise(bm25_search(index, query, flt, settings.bm25_top_n), top_k)
