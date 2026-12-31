"""The conditional edges: pure functions of the state and the settings (plan section 6).

A *conditional edge* is an if-statement the graph runs after a node. LangGraph calls it with the
state and it returns the NAME of the next node. These functions never change anything, so they
are tested with a plain dict and no graph (see `tests/agents/test_gates.py`).

Two LangGraph facts shape the design:

1. **An edge function cannot update the state.** It only chooses. So the *reason* a run stops
   cannot be written by the edge. Instead `stop_reason` is one pure function that looks at the
   state and says why the run must stop (or `None`). The edges use it to choose `handoff`, and
   the `handoff` node calls the same function to fill in the reason code. One rule, two users,
   no way for them to disagree.
2. **The GATE 1 shadow flag** (`gate1_shadow_fail`: c1 is low but the gate is not enforcing yet)
   must be recorded by a node, for the same reason. The options were a tiny extra `gate1` node
   or having `classify` do it. An extra node adds a step and a trace row nobody asked for, and
   doing it inside every `classify` (the stub now, the real one in S2) would copy the rule.
   So `record_gate1_shadow` wraps whatever `classify` node the graph is given and appends the
   flag to that node's own update. The flag then also shows in the `classify` trace row.
"""

import functools
from collections.abc import Callable, Mapping
from typing import Any

from rag.agents.constants import (
    BUDGET,
    CLASSIFY,
    DELIVER,
    DRAFT,
    FLAG_GATE1_SHADOW_FAIL,
    HANDOFF,
    LOW_CLASSIFICATION,
    LOW_RETRIEVAL,
    OTHER,
    OUT_OF_SCOPE,
    RETRIEVE,
    ROUTE,
)
from rag.settings import RagSettings


def _c1(state: Mapping[str, Any]) -> float:
    """The classification confidence; 0.0 if no classifier has written one (the safe reading)."""
    return (state.get("confidence") or {}).get("c1", 0.0)


def _issue_type(state: Mapping[str, Any]) -> str | None:
    return (state.get("classification") or {}).get("issue_type")


def _has_gap(state: Mapping[str, Any]) -> bool:
    """True when retrieval ran and some sub-question still lacks evidence."""
    evidence_ok = state.get("evidence_ok")
    return evidence_ok is not None and not (evidence_ok and all(evidence_ok.values()))


def budget_exhausted(state: Mapping[str, Any], settings: RagSettings) -> bool:
    """True when the run used up its token or wall-clock allowance (`traced` tracks them)."""
    budget = state.get("budget") or {}
    return (
        budget.get("tokens_used", 0) >= settings.agent_token_cap
        or budget.get("wall_s", 0.0) >= settings.agent_wall_clock_s
    )


def gate1_shadow_failed(state: Mapping[str, Any], settings: RagSettings) -> bool:
    """c1 is below THETA_STEP but GATE1_ENFORCE is off: we log the miss and carry on."""
    return (
        _issue_type(state) not in (None, OTHER)
        and _c1(state) < settings.theta_step
        and not settings.gate1_enforce
    )


def stop_reason(state: Mapping[str, Any], settings: RagSettings) -> str | None:
    """The reason code if the run must stop now, else None. Checked in pipeline order.

    Later checks only fire when their field exists, so the same function is correct after every
    node: right after `precheck` only the first rule can apply, after `draft` only the last.
    """
    if (state.get("precheck") or {}).get("blocked"):
        return OUT_OF_SCOPE
    if _issue_type(state) == OTHER:  # a human always takes class `other`, enforced or not
        return OUT_OF_SCOPE
    if _issue_type(state) and settings.gate1_enforce and _c1(state) < settings.theta_step:
        return LOW_CLASSIFICATION
    if _has_gap(state):
        if budget_exhausted(state, settings):  # checked first: the more basic reason to stop
            return BUDGET
        if state.get("iteration", 0) >= settings.agent_max_rounds:
            return LOW_RETRIEVAL
    if (state.get("draft") or {}).get("sufficiency") == "no":
        return OUT_OF_SCOPE
    return None


def after_precheck(state: Mapping[str, Any], settings: RagSettings) -> str:
    return HANDOFF if stop_reason(state, settings) else CLASSIFY


def after_classify(state: Mapping[str, Any], settings: RagSettings) -> str:
    """GATE 1: class `other` always stops; a low c1 stops only when GATE1_ENFORCE is on."""
    return HANDOFF if stop_reason(state, settings) else ROUTE


def after_retrieve(state: Mapping[str, Any], settings: RagSettings) -> str:
    """The loop: all evidence ok -> draft; a gap with rounds and budget left -> retrieve again."""
    if stop_reason(state, settings):
        return HANDOFF
    return RETRIEVE if _has_gap(state) else DRAFT


def after_draft(state: Mapping[str, Any], settings: RagSettings) -> str:
    return HANDOFF if stop_reason(state, settings) else DELIVER


def record_gate1_shadow(
    node: Callable[[Mapping], Mapping], settings: RagSettings
) -> Callable[[Mapping], dict[str, Any]]:
    """Wrap a `classify` node so a shadow-mode GATE 1 miss is recorded as a flag (see top)."""

    @functools.wraps(node)
    def wrapper(state: Mapping) -> dict[str, Any]:
        update = dict(node(state))
        if gate1_shadow_failed({**state, **update}, settings):  # the state as it will be
            update["flags"] = [*update.get("flags", []), FLAG_GATE1_SHADOW_FAIL]
        return update

    return wrapper
