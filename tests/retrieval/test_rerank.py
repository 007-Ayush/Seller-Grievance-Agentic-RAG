"""The cross-encoder reranker in hybrid search, with a fake model (no download, no network)."""

from collections.abc import Sequence

from rag.retrieval.rerank import UNAVAILABLE_NOTE, RerankerUnavailable
from rag.retrieval.search import SearchFilter, search_with_signals
from rag.settings import RagSettings
from tests.retrieval.test_retrieval import FakeProvider, Index, index  # noqa: F401  (fixture)

QUERY = "late shipment suspension referral fee"


class FakeReranker:
    """Loves the referral-fee passage, dislikes everything else."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [5.0 if "referral" in passage else -3.0 for passage in passages]


class BrokenReranker:
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        raise RerankerUnavailable("model missing")


def run(index: Index, settings: RagSettings, **kwargs: object):
    return search_with_signals(
        index,
        FakeProvider(),
        QUERY,
        settings,
        mode="hybrid",
        flt=SearchFilter("real"),
        top_k=5,
        **kwargs,
    )


def test_rerank_reorders_candidates_and_sets_scores_and_signals(
    index: Index, settings: RagSettings
) -> None:
    plain, plain_signals = run(index, settings)
    hits, signals = run(index, settings, reranker=FakeReranker())

    assert plain_signals and plain_signals.rerank_top1 is None
    assert all(hit.rerank_score is None for hit in plain)
    assert [hit.chunk.chunk_id for hit in hits][0] == "real-b"  # the reranker's favourite first
    assert hits[0].rerank_score == 5.0 and all(hit.rerank_score is not None for hit in hits)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    assert sorted(h.chunk.chunk_id for h in hits) == sorted(h.chunk.chunk_id for h in plain)
    assert [h.chunk.dedup_group for h in hits].count("dup-1") <= 1  # collapse still applies
    assert signals and signals.rerank_top1 == 5.0 and signals.rerank_top3_mean is not None
    assert signals.idf_coverage == plain_signals.idf_coverage  # coverage ignores the reranking


def test_an_unavailable_reranker_falls_back_to_the_rrf_order_with_one_warning(
    index: Index, settings: RagSettings
) -> None:
    plain, _ = run(index, settings)
    notes: list[str] = []

    hits, signals = run(index, settings, reranker=BrokenReranker(), notes=notes)

    assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in plain]
    assert all(hit.rerank_score is None for hit in hits)
    assert signals and signals.rerank_top1 is None
    assert notes == [UNAVAILABLE_NOTE]
