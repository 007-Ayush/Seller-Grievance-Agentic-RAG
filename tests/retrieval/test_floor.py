"""The hard relevance floor: search layer, pipeline (no sources, no LLM), calibration rule."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

import rag.pipeline as pipeline
import rag.retrieval.search as search
from eval.calibrate_floor import recommend
from eval.probes import load_probes
from rag.floor import BelowFloor, floor_for, floor_reason
from rag.generation import FakeLLM
from rag.pipeline import AskResources, run_ask_stream
from rag.retrieval.search import SearchFilter, search_with_signals
from rag.settings import RagSettings
from tests.generation.test_generation import HITS
from tests.retrieval.test_retrieval import FakeProvider, Index, index  # noqa: F401  (fixture)

QUERY = "late shipment suspension referral fee"
FLOORS = RagSettings(
    retrieval_floor_enabled=True,
    retrieval_floor_dense_hybrid=0.55,
    retrieval_floor_dense_basic=0.45,
    gate_enabled=False,
)


def test_search_raises_below_the_floor_in_hybrid_and_basic(
    index: Index, settings: RagSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    flt = SearchFilter("real")
    hits, signals = search_with_signals(index, FakeProvider(), QUERY, settings, flt=flt)
    assert hits and signals
    top = signals.dense_top1
    with pytest.raises(BelowFloor) as blocked:  # hybrid: nothing is ranked or reranked
        search_with_signals(index, FakeProvider(), QUERY, settings, flt=flt, floor=top + 0.01)
    assert blocked.value.dense_top1 == pytest.approx(top)
    assert str(blocked.value) == floor_reason(top, top + 0.01)
    assert search_with_signals(index, FakeProvider(), QUERY, settings, flt=flt, floor=top - 0.01)[0]

    fixed = SimpleNamespace(info=SimpleNamespace(fixed_collection="chunks_fixed"))
    weak = [replace(HITS[0], score=0.30)]
    monkeypatch.setattr(search, "dense_search", lambda *args, **kwargs: weak)
    with pytest.raises(BelowFloor):  # basic: the best raw cosine is below the floor
        search_with_signals(fixed, FakeProvider(), QUERY, settings, mode="basic", floor=0.45)
    ok = search_with_signals(fixed, FakeProvider(), QUERY, settings, mode="basic", floor=0.25)
    assert ok[0] == weak
    assert floor_for(FLOORS, "basic") == 0.45 and floor_for(FLOORS, "dense") is None


@pytest.mark.parametrize("mode", ["basic", "hybrid"])
def test_a_blocked_question_has_no_sources_and_never_reaches_the_llm(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    class Quiet:
        def close(self) -> None:
            pass

    seen: list[float | None] = []

    def fake_search(*args: object, floor: float | None = None, **kwargs: object):
        seen.append(floor)
        if floor is not None:
            raise BelowFloor(0.41, floor)
        return list(HITS), None

    llm = FakeLLM(['{"claims": [], "not_covered": [], "missing_info": []}'])
    monkeypatch.setattr(pipeline, "search_with_signals", fake_search)
    resources = AskResources(provider=None, index=Quiet(), llm=llm)

    case = "a recipe for pancakes"
    events = list(run_ask_stream(case, mode=mode, resources=resources, settings=FLOORS))
    result = events[-1][1]

    assert [kind for kind, _ in events] == ["blocked", "done"]  # no 'retrieved', no deltas
    assert result.floor_blocked and not result.gated and not result.hits and not llm.calls
    assert result.floor_reason == floor_reason(0.41, floor_for(FLOORS, mode) or 0)
    assert result.answer.not_covered and not result.answer.claims
    off = FLOORS.model_copy(update={"retrieval_floor_enabled": False})  # --no-floor
    asked = run_ask_stream(case, mode=mode, resources=resources, settings=off)
    assert not list(asked)[-1][1].floor_blocked and seen[-1] is None


def test_the_floor_rule_and_the_probe_file() -> None:
    probes = load_probes()
    groups = [probe.group for probe in probes]
    assert groups.count("unrelated") == 40 and groups.count("adjacent") == 8
    assert len({probe.id for probe in probes}) == len(probes)

    separable = recommend([0.30, 0.41], [0.66, 0.70])  # bound 0.63; highest unrelated + 0.02
    assert (separable.floor, separable.separable) == (0.43, True)
    far = recommend([0.30, 0.41], [0.90])  # plenty of room: highest unrelated + 0.02
    assert far.floor == 0.43
    tied = recommend([0.30, 0.70], [0.66, 0.80])  # overlap: zero false blocks, probes pass
    assert (tied.floor, tied.separable) == (0.63, False)
    capped = recommend([0.30], [0.80], cap=0.64)  # never stricter than the hybrid gate
    assert capped.floor == 0.32 and not capped.capped
    assert recommend([0.60], [0.70], cap=0.30).floor == 0.30
