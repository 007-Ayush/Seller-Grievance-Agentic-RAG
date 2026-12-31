"""Dense, BM25 and hybrid (RRF) retrieval over a loaded `Index`.

Every search function returns ranked `Hit`s. `scope` filters are applied inside each retriever, so
real and synthetic documents are never mixed unless the caller asks for `all`.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

from rag.chunking.models import Chunk
from rag.constants import ALL, BASIC, BM25, DENSE, EXPAND_MODES, HYBRID, REAL, SCOPES
from rag.embedding.base import EmbeddingProvider
from rag.floor import BelowFloor
from rag.retrieval.families import doc_ids_for_families
from rag.retrieval.hit import Hit
from rag.retrieval.index import (
    COLLECTION,
    COLLECTION_FIXED,
    Index,
    IndexNotBuilt,
    qdrant_modules,
    tokenize,
)
from rag.retrieval.rerank import (
    UNAVAILABLE_NOTE,
    Reranker,
    RerankerUnavailable,
    rerank_candidates,
)
from rag.retrieval.siblings import expand_siblings
from rag.retrieval.signals import RetrievalSignals, compute_signals
from rag.settings import RagSettings

# The values of `rag.constants.RETRIEVAL_MODES`.
Mode = Literal["dense", "bm25", "hybrid", "basic"]


@dataclass(frozen=True)
class SearchFilter:
    """Which chunks may be returned: a scope, optionally a doc type, optionally doc families.

    `doc_families` (None = no family restriction, exactly the behaviour before routing existed)
    is how the agent's `route` step narrows a search. Chunks do not store their family, so the
    family names are turned into the allowed `doc_id`s through the corpus manifest
    (`rag.retrieval.families`); both retrievers then filter on `doc_id`. An empty collection is
    an error, not "match nothing": "no restriction" is spelled `None`.
    """

    scope: str = REAL
    doc_type: str | None = None
    doc_families: Collection[str] | None = None

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {self.scope!r}")
        if self.doc_families is not None:
            if not self.doc_families:
                raise ValueError("doc_families is empty: use None for no family restriction")
            # frozen dataclass: normalise through object.__setattr__ (a tuple or list is fine)
            object.__setattr__(self, "doc_families", frozenset(self.doc_families))

    @cached_property
    def allowed_doc_ids(self) -> frozenset[str] | None:
        """The `doc_id`s of the requested families (None without a family restriction).

        Resolved on first use and then kept, so BM25 does not re-read the manifest per chunk.
        """
        if self.doc_families is None:
            return None
        return doc_ids_for_families(self.doc_families)

    def allows(self, chunk: Chunk) -> bool:
        if self.scope != ALL and chunk.scope != self.scope:
            return False
        if self.doc_type is not None and chunk.doc_type != self.doc_type:
            return False
        allowed = self.allowed_doc_ids
        return allowed is None or chunk.doc_id in allowed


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
    if flt.scope != ALL:
        conditions.append(
            models.FieldCondition(key="scope", match=models.MatchValue(value=flt.scope))
        )
    if flt.doc_type:
        conditions.append(
            models.FieldCondition(key="doc_type", match=models.MatchValue(value=flt.doc_type))
        )
    if flt.allowed_doc_ids is not None:  # a family filter, as an allow-list of doc ids
        conditions.append(
            models.FieldCondition(
                key="doc_id", match=models.MatchAny(any=sorted(flt.allowed_doc_ids))
            )
        )
    response = index.client().query_points(
        collection_name=collection,
        query=provider.embed_query(query),
        query_filter=models.Filter(must=conditions) if conditions else None,
        limit=n,
        with_payload=True,
    )
    return [
        Hit(Chunk.from_dict(point.payload), float(point.score), rank, DENSE)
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
            hits.append(Hit(index.chunks[i], scores[i], len(hits) + 1, BM25))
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
    return [Hit(chunks[cid], scores[cid], rank, HYBRID) for rank, cid in enumerate(ordered, 1)]


def weigh(hits: Sequence[Hit]) -> list[Hit]:
    """Apply chunk weights: best first, ranks 1..n, `score` = the weighted score."""
    weighted = sorted(
        ((h.score * h.chunk.weight, h) for h in hits),
        key=lambda pair: (-pair[0], pair[1].chunk.chunk_id),
    )
    return [replace(hit, score=score, rank=rank) for rank, (score, hit) in enumerate(weighted, 1)]


def collapse(hits: Sequence[Hit], top_k: int) -> list[Hit]:
    """Keep only the first (best) hit per dedup_group, return the first `top_k`, ranks 1..n."""
    seen_groups: set[str] = set()
    final: list[Hit] = []
    for hit in hits:
        group = hit.chunk.dedup_group
        if group is not None:
            if group in seen_groups:
                continue
            seen_groups.add(group)
        final.append(replace(hit, rank=len(final) + 1))
        if len(final) == top_k:
            break
    return final


def finalise(hits: Sequence[Hit], top_k: int) -> list[Hit]:
    """Apply chunk weights, keep only the best hit per dedup_group, return the top `top_k`."""
    return collapse(weigh(hits), top_k)


def expansion_plan(settings: RagSettings, override: str | None, procedural: bool) -> str:
    """'on', 'skipped' (a not-how-to question in 'procedural' mode) or 'off' for hybrid search.

    `override` (a CLI flag or the UI choice) wins over the settings; without one, EXPAND_SIBLINGS
    =false means off and otherwise EXPAND_MODE decides.
    """
    mode = override or (settings.expand_mode if settings.expand_siblings else "off")
    if mode not in EXPAND_MODES:
        raise ValueError(f"expand must be one of {', '.join(EXPAND_MODES)}, got {mode!r}")
    if mode == "off":
        return "off"
    return "on" if mode == "always" or procedural else "skipped"


def hybrid_search_with_signals(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    settings: RagSettings,
    top_k: int = 5,
    expand: str | None = None,
    procedural: bool = False,
    question: str | None = None,
    reranker: Reranker | None = None,
    notes: list[str] | None = None,
    floor: float | None = None,
) -> tuple[list[Hit], RetrievalSignals]:
    """Dense + BM25 candidates fused with RRF, weighted, (reranked,) de-duplicated, step-expanded.

    With a `reranker`, the best `settings.rerank_candidates` weighted candidates are scored by the
    cross-encoder (on `question`, the seller's own wording) and ordered by that score (ties keep
    the RRF order); the duplicate collapse and top_k cut come after, so the ranks are consistent.
    If the reranker is unavailable the RRF order is used and `notes` gets one warning.

    Step expansion (see `expansion_plan`; `expand` is 'procedural', 'always' or 'off', default from
    the settings) groups each retrieved numbered procedure into one block (intro, then Step 1, 2,
    3...), adding the steps that were not retrieved, so the result can be longer than `top_k`.
    `procedural` says the question is a how-to: it enables expansion in 'procedural' mode and
    moves the best block to the front.

    Also returns the confidence signals of the raw candidate lists (see `rag.retrieval.signals`).
    `idf_coverage` always looks at the RRF-ordered top hits, so the non-rerank gate rule means the
    same thing with the reranker on and off.

    With a `floor`, a best dense similarity below it raises `BelowFloor` right after the dense
    search: nothing is ranked, reranked or expanded (see `rag.floor`).
    """
    dense = dense_search(index, provider, query, flt, settings.dense_top_n)
    if floor is not None and dense and dense[0].score < floor:
        raise BelowFloor(dense[0].score, floor)
    sparse = bm25_search(index, query, flt, settings.bm25_top_n)
    fused = rrf_fuse([dense, sparse], settings.rrf_k)
    ranked = finalise(fused, top_k)
    hits, rerank_scores = ranked, None
    if reranker is not None:
        try:
            candidates = weigh(fused)[: max(settings.rerank_candidates, top_k)]
            reordered, rerank_scores = rerank_candidates(question or query, candidates, reranker)
            hits = collapse(reordered, top_k)
        except RerankerUnavailable:
            hits, rerank_scores = ranked, None
            if notes is not None and UNAVAILABLE_NOTE not in notes:
                notes.append(UNAVAILABLE_NOTE)
    signals = compute_signals(
        index,
        question=question or query,
        search_query=query,
        dense=dense,
        sparse=sparse,
        ranked=ranked,
        rerank_scores=rerank_scores,
    )
    if expansion_plan(settings, expand, procedural) == "on":
        hits = expand_siblings(
            hits,
            index.siblings,
            top_n=settings.expand_top_n,
            max_added=settings.expand_max,
            max_tokens=settings.expand_max_tokens,
            procedure_first=procedural,
        )
    return hits, signals


def hybrid_search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    settings: RagSettings,
    top_k: int = 5,
    expand: str | None = None,
    procedural: bool = False,
) -> list[Hit]:
    """The hits of `hybrid_search_with_signals`."""
    return hybrid_search_with_signals(
        index, provider, query, flt, settings, top_k, expand, procedural
    )[0]


def basic_search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    flt: SearchFilter,
    top_k: int = 5,
    floor: float | None = None,
) -> list[Hit]:
    """Version A: dense top-k over the fixed-size chunks (no BM25, no weights, no dedup).

    A best similarity below `floor` raises `BelowFloor` (see `rag.floor`).
    """
    if not index.info.fixed_collection:
        raise IndexNotBuilt(
            "no fixed-size chunk collection yet: run `uv run python -m rag.ingest`"
        )
    hits = dense_search(index, provider, query, flt, top_k, collection=COLLECTION_FIXED)
    if floor is not None and hits and hits[0].score < floor:
        raise BelowFloor(hits[0].score, floor)
    return hits


def search_with_signals(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    settings: RagSettings,
    *,
    mode: Mode = HYBRID,
    flt: SearchFilter | None = None,
    top_k: int = 5,
    expand: str | None = None,
    procedural: bool = False,
    question: str | None = None,
    reranker: Reranker | None = None,
    notes: list[str] | None = None,
    floor: float | None = None,
) -> tuple[list[Hit], RetrievalSignals | None]:
    """Run one retrieval mode; weights and dedup_group collapsing apply to every mode.

    `expand`, `procedural`, `reranker` and `notes` only matter for hybrid (see
    `hybrid_search_with_signals`); basic is the unchanged baseline. Signals exist for hybrid only.
    `floor` (hybrid and basic) raises `BelowFloor` for a question unrelated to every document.
    """
    flt = flt or SearchFilter()
    if mode == HYBRID:
        return hybrid_search_with_signals(
            index,
            provider,
            query,
            flt,
            settings,
            top_k,
            expand,
            procedural,
            question,
            reranker,
            notes,
            floor,
        )
    if mode == BASIC:
        return basic_search(index, provider, query, flt, top_k, floor), None
    if mode == DENSE:
        dense = dense_search(index, provider, query, flt, settings.dense_top_n)
        return finalise(dense, top_k), None
    return finalise(bm25_search(index, query, flt, settings.bm25_top_n), top_k), None


@dataclass(frozen=True)
class SearchOutcome:
    """What `search_chunks` found: the hits (empty when blocked), signals, notes, the floor stop."""

    hits: list[Hit]
    signals: RetrievalSignals | None  # hybrid only (None when blocked)
    notes: list[str]  # warnings from the search, e.g. 'rerank unavailable: ...'
    blocked: BelowFloor | None = None  # set when the relevance floor stopped the search


def search_chunks(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    settings: RagSettings,
    *,
    mode: Mode,
    flt: SearchFilter,
    top_k: int,
    expand: str | None = None,
    procedural: bool = False,
    question: str | None = None,
    reranker: Reranker | None = None,
    floor: float | None = None,
) -> SearchOutcome:
    """The one retrieval call shared by `rag.pipeline.retrieve` and `python -m rag.search`.

    `query` is the search text (already normalised for the mode, see `rag.retrieval.query`) and
    `question` the seller's own wording (what the reranker reads). `mode` is any of
    `rag.constants.RETRIEVAL_MODES`; `flt` the scope / doc_type filter; `expand` and `procedural`
    drive hybrid step expansion; `reranker` (hybrid only) re-orders the candidates; `floor` is the
    dense-similarity floor of the mode (`rag.floor.floor_for`, None for no floor).

    A question below the floor is not an error: the outcome has no hits and `blocked` set to the
    `BelowFloor` (its message is the reason). Other failures (`IndexProblem`,
    `EmbeddingUnavailable`, ...) propagate; the caller decides how to report them. The caller
    also owns the index and provider and closes them.
    """
    notes: list[str] = []
    try:
        hits, signals = search_with_signals(
            index,
            provider,
            query,
            settings,
            mode=mode,
            flt=flt,
            top_k=top_k,
            expand=expand,
            procedural=procedural,
            question=question,
            reranker=reranker,
            notes=notes,
            floor=floor,
        )
    except BelowFloor as exc:
        return SearchOutcome([], None, notes, exc)
    return SearchOutcome(list(hits), signals, notes)


def search(
    index: Index,
    provider: EmbeddingProvider,
    query: str,
    settings: RagSettings,
    *,
    mode: Mode = HYBRID,
    flt: SearchFilter | None = None,
    top_k: int = 5,
    expand: str | None = None,
    procedural: bool = False,
) -> list[Hit]:
    """The hits of `search_with_signals`."""
    return search_with_signals(
        index,
        provider,
        query,
        settings,
        mode=mode,
        flt=flt,
        top_k=top_k,
        expand=expand,
        procedural=procedural,
    )[0]
