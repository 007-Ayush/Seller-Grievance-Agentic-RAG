"""Gate tables: each conditional edge as a pure function of a plain dict (no graph needed)."""

import pytest

from rag.agents.gates import (
    after_classify,
    after_draft,
    after_precheck,
    after_retrieve,
    gate1_shadow_failed,
    record_gate1_shadow,
    stop_reason,
)


def classified(issue_type: str = "appeal", c1: float = 0.95) -> dict:
    return {
        "precheck": {"blocked": False},
        "classification": {"issue_type": issue_type},
        "confidence": {"c1": c1},
    }


@pytest.mark.parametrize(("blocked", "expected"), [(True, "handoff"), (False, "classify")])
def test_after_precheck(make_settings, blocked, expected) -> None:
    state = {"precheck": {"blocked": blocked}}
    assert after_precheck(state, make_settings()) == expected


@pytest.mark.parametrize(
    ("issue_type", "c1", "enforce", "expected"),
    [
        ("appeal", 0.95, False, "route"),
        ("appeal", 0.90, True, "route"),  # exactly THETA_STEP passes: the test is strictly below
        ("appeal", 0.70, False, "route"),  # shadow mode: continue
        ("appeal", 0.70, True, "handoff"),
        ("other", 0.99, False, "handoff"),  # `other` always stops
        ("other", 0.99, True, "handoff"),
    ],
)
def test_after_classify(make_settings, issue_type, c1, enforce, expected) -> None:
    settings = make_settings(gate1_enforce=enforce)
    assert after_classify(classified(issue_type, c1), settings) == expected


@pytest.mark.parametrize(
    ("evidence_ok", "iteration", "wall_s", "expected"),
    [
        ({"q1": True, "q2": True}, 1, 0.0, "draft"),
        ({"q1": True, "q2": False}, 1, 0.0, "retrieve"),
        ({"q1": True, "q2": False}, 2, 0.0, "retrieve"),
        ({"q1": True, "q2": False}, 3, 0.0, "handoff"),  # cap reached
        ({"q1": True, "q2": False}, 1, 90.0, "handoff"),  # budget gone
        ({"q1": True, "q2": True}, 3, 90.0, "draft"),  # complete evidence is never thrown away
        ({}, 1, 0.0, "retrieve"),  # no verdict at all counts as a gap
    ],
)
def test_after_retrieve(make_settings, evidence_ok, iteration, wall_s, expected) -> None:
    state = {
        **classified(),
        "evidence_ok": evidence_ok,
        "iteration": iteration,
        "budget": {"tokens_used": 0, "wall_s": wall_s},
    }
    assert after_retrieve(state, make_settings()) == expected


@pytest.mark.parametrize(
    ("sufficiency", "expected"), [("no", "handoff"), ("yes", "deliver"), ("partly", "deliver")]
)
def test_after_draft(make_settings, sufficiency, expected) -> None:
    state = {**classified(), "evidence_ok": {"q1": True}, "draft": {"sufficiency": sufficiency}}
    assert after_draft(state, make_settings()) == expected


def test_stop_reason_codes(make_settings) -> None:
    settings = make_settings()
    gap = {**classified(), "evidence_ok": {"q1": False}}
    assert stop_reason({"precheck": {"blocked": True}}, settings) == "OUT_OF_SCOPE"
    assert stop_reason(classified("other"), settings) == "OUT_OF_SCOPE"
    assert stop_reason(classified(c1=0.5), settings) is None
    assert (
        stop_reason(classified(c1=0.5), make_settings(gate1_enforce=True)) == "LOW_CLASSIFICATION"
    )
    assert stop_reason({**gap, "iteration": 3}, settings) == "LOW_RETRIEVAL"
    assert stop_reason({**gap, "iteration": 1}, settings) is None
    budget = {"tokens_used": 6000, "wall_s": 0.0}
    assert stop_reason({**gap, "iteration": 3, "budget": budget}, settings) == "BUDGET"  # first
    assert stop_reason({**classified(), "draft": {"sufficiency": "no"}}, settings) == "OUT_OF_SCOPE"


def test_shadow_flag_only_when_not_enforced_and_not_other(make_settings) -> None:
    shadow, enforcing = make_settings(), make_settings(gate1_enforce=True)
    assert gate1_shadow_failed(classified(c1=0.7), shadow)
    assert not gate1_shadow_failed(classified(c1=0.7), enforcing)
    assert not gate1_shadow_failed(classified(c1=0.95), shadow)
    assert not gate1_shadow_failed(classified("other", c1=0.1), shadow)  # it stops anyway
    assert not gate1_shadow_failed({}, shadow)  # classify has not run


def test_record_gate1_shadow_adds_to_the_nodes_own_flags(make_settings) -> None:
    def classify(state):
        return {
            "classification": {"issue_type": "appeal"},
            "confidence": {"c1": 0.5},
            "flags": ["other_flag"],
        }

    wrapped = record_gate1_shadow(classify, make_settings())
    assert wrapped({})["flags"] == ["other_flag", "gate1_shadow_fail"]
