"""`search_chunks`, the one retrieval call behind `rag.pipeline.retrieve` and `rag.search`."""

import pytest

from rag.floor import floor_reason
from rag.retrieval.search import SearchFilter, search_chunks, search_with_signals
from rag.settings import RagSettings
from tests.retrieval.test_retrieval import FakeProvider, Index, index  # noqa: F401  (fixture)

QUERY = "late shipment suspension referral fee"


def test_search_chunks_serves_every_mode_and_reports_the_floor(
    index: Index,  # noqa: F811 (fixture)
    settings: RagSettings,
) -> None:
    flt = SearchFilter("real")

    def run(**kwargs: object):
        return search_chunks(index, FakeProvider(), QUERY, settings, flt=flt, top_k=3, **kwargs)

    hybrid = run(mode="hybrid")
    direct, signals = search_with_signals(index, FakeProvider(), QUERY, settings, flt=flt, top_k=3)
    assert [h.chunk.chunk_id for h in hybrid.hits] == [h.chunk.chunk_id for h in direct]
    assert signals is not None and hybrid.signals is not None and not hybrid.blocked
    assert hybrid.signals.dense_top1 == pytest.approx(signals.dense_top1)
    assert hybrid.notes == []

    for mode in ("dense", "bm25"):  # single retrievers: hits, no signals
        found = run(mode=mode)
        assert found.hits and found.signals is None and not found.blocked
        assert {hit.source for hit in found.hits} == {mode}

    floor = signals.dense_top1 + 0.01
    blocked = run(mode="hybrid", floor=floor)  # below the floor: no hits, the reason is kept
    assert blocked.hits == [] and blocked.signals is None
    assert str(blocked.blocked) == floor_reason(signals.dense_top1, floor)
    assert pytest.approx(blocked.blocked.dense_top1) == signals.dense_top1
