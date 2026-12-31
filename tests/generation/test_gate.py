"""The confidence gate: the decision, the calibration AUC and the pipeline without an LLM call."""

from dataclasses import replace

import pytest

import rag.retrieval.search as search
from eval.calibrate_gate import auc
from rag.gate import check, decide
from rag.generation import FakeLLM
from rag.pipeline import AskResources, run_ask
from rag.retrieval.signals import RetrievalSignals
from rag.settings import RagSettings
from tests.generation.test_generation import HITS

SETTINGS = RagSettings(gate_enabled=True, gate_dense_min=0.6, gate_coverage_min=0.3)
WEAK = RetrievalSignals(dense_top1=0.55, dense_top3_mean=0.5, bm25_top1_norm=0.2, idf_coverage=0.5)
STRONG = RetrievalSignals(dense_top1=0.8, dense_top3_mean=0.7, bm25_top1_norm=0.6, idf_coverage=0.9)


def test_the_gate_abstains_below_either_threshold_and_only_for_hybrid() -> None:
    assert decide(WEAK, SETTINGS).abstain and "dense 0.55 < 0.60" in decide(WEAK, SETTINGS).reason
    low_coverage = RetrievalSignals(0.8, 0.7, 0.6, 0.1)
    assert decide(low_coverage, SETTINGS).abstain
    assert not decide(STRONG, SETTINGS).abstain and not decide(None, SETTINGS).abstain
    assert check(WEAK, SETTINGS, mode="basic") is None  # basic is the ungated baseline
    assert check(WEAK, SETTINGS, mode="hybrid", enabled=False) is None  # --no-gate
    assert check(WEAK, SETTINGS, mode="hybrid").abstain  # type: ignore[union-attr]


def test_auc_is_one_for_perfect_separation_and_half_for_ties() -> None:
    assert auc([0.8, 0.9], [0.1, 0.2]) == 1.0
    assert auc([0.1, 0.2], [0.8, 0.9]) == 0.0
    assert auc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert auc([], [0.5]) is None


def test_the_gate_ignores_the_rerank_scores() -> None:
    terrible = replace(STRONG, rerank_top1=-9.0, rerank_top3_mean=-9.0)
    great = replace(WEAK, rerank_top1=9.0, rerank_top3_mean=9.0)

    assert not decide(terrible, SETTINGS).abstain  # strong dense + coverage: passes
    assert decide(great, SETTINGS).abstain  # weak dense: gated, whatever the reranker says
    assert decide(great, SETTINGS).reason == decide(WEAK, SETTINGS).reason
    assert "rerank" not in decide(great, SETTINGS).reason
    equal = RetrievalSignals(0.6, 0.6, 0.5, 0.3)  # exactly at both thresholds: passes
    assert not decide(equal, SETTINGS).abstain


@pytest.mark.parametrize(("signals", "gated"), [(WEAK, True), (STRONG, False)])
def test_a_gated_question_never_reaches_the_llm(
    monkeypatch: pytest.MonkeyPatch, signals: RetrievalSignals, gated: bool
) -> None:
    class Index:
        def close(self) -> None:
            pass

    reply = '{"claims": [], "not_covered": [], "missing_info": []}'
    llm = FakeLLM([reply])
    monkeypatch.setattr(
        search, "search_with_signals", lambda *args, **kwargs: (list(HITS), signals)
    )
    resources = AskResources(provider=None, index=Index(), llm=llm)

    result = run_ask("my case", mode="hybrid", resources=resources, settings=SETTINGS)

    assert result.gated is gated and result.signals == signals
    assert bool(llm.calls) is not gated  # gated: no LLM call at all
    if gated:
        assert result.hits and result.gate_reason.startswith("weak evidence")
        assert result.answer.not_covered and not result.answer.claims
