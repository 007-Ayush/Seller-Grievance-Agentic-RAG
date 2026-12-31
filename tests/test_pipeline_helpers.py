"""Shared pipeline helpers: mode validation and the wording both front ends render from."""

from types import SimpleNamespace

import pytest

import demo.components as components
from rag.ask import format_abstained, format_model_abstained
from rag.gate import GateDecision, decide
from rag.generation.answer import Answer
from rag.messages import (
    ABSTAINED,
    CLOSEST_LOW_CONFIDENCE,
    NOT_COVERED_TITLE,
    SOURCES_DO_NOT_ANSWER,
    WEAK_EVIDENCE,
)
from rag.pipeline import AskError, validate_mode
from rag.retrieval.signals import RetrievalSignals
from rag.settings import RagSettings


def test_validate_mode_accepts_the_modes_and_rejects_the_rest_with_the_same_message() -> None:
    validate_mode("basic")
    validate_mode("hybrid")
    with pytest.raises(AskError) as error:
        validate_mode("dense")
    assert str(error.value) == "unknown mode 'dense'; use one of basic, hybrid"


def test_cli_and_demo_banners_render_from_the_same_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weak = RetrievalSignals(0.1, 0.1, 0.0, 0.0, None, None)
    reason = decide(weak, RagSettings(gate_dense_min=0.5)).reason
    assert reason.startswith(f"{WEAK_EVIDENCE}: ")

    lines = format_abstained(GateDecision(True, reason, None), []).splitlines()
    assert lines[0] == f"{ABSTAINED}: {reason}" and f"{CLOSEST_LOW_CONFIDENCE}:" in lines
    model_no = Answer(not_covered=["x"], sufficiency="no")
    cli = format_model_abstained(model_no, [], "hybrid")
    assert cli.splitlines()[0] == f"{ABSTAINED}: {SOURCES_DO_NOT_ANSWER}"
    assert NOT_COVERED_TITLE in cli.splitlines()

    shown: list[str] = []
    record = lambda text, *args, **kwargs: shown.append(text)  # noqa: E731
    fake_st = SimpleNamespace(warning=record, markdown=record, info=record, caption=record)
    monkeypatch.setattr(components, "st", fake_st)
    components._render_gated(SimpleNamespace(gate_reason=reason, signals=None, hits=[]))
    assert shown[0].startswith(f"**{ABSTAINED}: {WEAK_EVIDENCE}.**")
    assert f"**{CLOSEST_LOW_CONFIDENCE}**" in shown
