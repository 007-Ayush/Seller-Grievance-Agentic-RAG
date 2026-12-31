"""STUB nodes: fake, deterministic stand-ins for every node of the graph.

!!! These stubs are REPLACED, one by one, in steps S1 to S6 of plan.md (route -> S1, DONE;
classify -> S2, decompose -> S4, retrieve -> S5, draft and handoff -> S6). They exist so the whole
graph (edges, loop, trace, CLI) can be built and tested first, with no LLM, no retrieval and no
Ollama.
Nothing here is real behaviour. Do not read these values as results.

How a stub decides: ONLY by markers in `case_text`, so every path of the graph can be reached
from a test or the command line (table in `docs/agent.md`). No marker means the happy path.

A node is a plain function: state in, partial update out. It returns only the fields it changed.
"""

from collections.abc import Callable, Mapping
from typing import Any

from rag.agents.constants import (
    APPEAL,
    CLASSIFY,
    DECISION_DELIVER,
    DECISION_HANDOFF,
    DECOMPOSE,
    DELIVER,
    DRAFT,
    FLAG_ROUTE_WIDENED,
    HANDOFF,
    OTHER,
    PRECHECK,
    RETRIEVE,
)
from rag.agents.gates import stop_reason
from rag.agents.trace import note
from rag.settings import RagSettings

# Markers a case text can contain to steer the stubs.
UNRELATED, OTHER_CLASS, LOW_C1, GAP, NO_SUFFICIENCY = (
    "[unrelated]",
    "[other]",
    "[lowc1]",
    "[gap]",
    "[nosuff]",
)
MARKERS = (UNRELATED, OTHER_CLASS, LOW_C1, GAP, NO_SUFFICIENCY)

_SUB_QUESTION_IDS = ("q1", "q2")


def _has(state: Mapping[str, Any], marker: str) -> bool:
    return marker in state.get("case_text", "")


def precheck(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. Real S-step: the relevance floor on the raw case text (an existing function)."""
    blocked = _has(state, UNRELATED)
    dense_top1 = 0.31 if blocked else 0.82
    return note(
        {
            "precheck": {
                "blocked": blocked,
                "reason": "unrelated" if blocked else None,
                "dense_top1": dense_top1,
            }
        },
        {"blocked": blocked, "dense_top1": dense_top1},
    )


def classify(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. Real version (S2): K+1 LLM calls, majority vote, c1 = vote share."""
    issue_type = OTHER if _has(state, OTHER_CLASS) else APPEAL
    low = _has(state, LOW_C1)
    c1 = 0.7 if low else 0.95
    votes = {issue_type: 2, "suspension_termination": 1} if low else {issue_type: 3}
    classification = {
        "issue_type": issue_type,
        "fulfilment_type": "unknown",
        "action_level": "unknown",
        "account_status": "unknown",
        "urgency": "unknown",
        "votes": votes,
    }
    return note(
        {"classification": classification, "confidence": {"c1": c1}, "missing_info": []},
        {"issue_type": issue_type, "c1": c1, "votes": votes},
    )


def decompose(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. Real version (S4): 1 to 4 sub-questions from the case. Texts here are fixed."""
    facets = ("rule", "deadline")
    questions = [
        {"id": qid, "text": f"stub sub-question {n}", "facet": facet}
        for n, (qid, facet) in enumerate(zip(_SUB_QUESTION_IDS, facets, strict=True), start=1)
    ]
    return note({"sub_questions": questions}, {"sub_questions": [q["id"] for q in questions]})


def retrieve(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. Real version (S5): one rung of the retrieval ladder with tools.

    Counts the round, widens the search from round 2 (plan D7) and says which sub-questions now
    have evidence. With `[gap]`, `q2` never does, so the loop runs until the round cap.
    """
    iteration = state.get("iteration", 0) + 1
    already_ok = state.get("evidence_ok") or {}
    evidence_ok = {qid: not (qid == "q2" and _has(state, GAP)) for qid in _SUB_QUESTION_IDS}
    update: dict[str, Any] = {
        "iteration": iteration,
        "evidence_ok": evidence_ok,
        "evidence": [
            {
                "chunk_id": f"stub-chunk-{qid}",
                "sub_question_id": qid,
                "scores": {"rerank": 0.9},
                "round": iteration,
            }
            for qid, ok in evidence_ok.items()
            if ok and not already_ok.get(qid)
        ],
    }
    routed = state.get("route") or {}
    if iteration >= 2 and not routed.get("widened"):
        update["route"] = {**routed, "widened": True}
        update["flags"] = [FLAG_ROUTE_WIDENED]
    return note(update, {"round": iteration, "ok": evidence_ok})


def draft(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. Real version (S6): `generate_answer` on the merged evidence, quotes verified."""
    sufficiency = "no" if _has(state, NO_SUFFICIENCY) else "yes"
    return note({"draft": {"claims": [], "sufficiency": sufficiency}}, {"sufficiency": sufficiency})


def deliver(state: Mapping[str, Any]) -> dict[str, Any]:
    """STUB. The answer goes out with its citations (the final node on the happy path)."""
    return note({"decision": DECISION_DELIVER, "handoff": None}, {"decision": DECISION_DELIVER})


def make_handoff(settings: RagSettings) -> Callable[[Mapping], dict[str, Any]]:
    """STUB factory (real version in S6). The node needs the settings to ask `stop_reason` why."""

    def handoff(state: Mapping[str, Any]) -> dict[str, Any]:
        reason = stop_reason(state, settings)
        if reason is None:  # a bug in the wiring: fail loudly rather than invent a reason
            raise RuntimeError("handoff was reached but nothing says why the run stopped")
        package = {
            "sub_question_ids": [q["id"] for q in state.get("sub_questions", [])],
            "evidence_ids": [item["chunk_id"] for item in state.get("evidence", [])],
        }
        return note(
            {"decision": DECISION_HANDOFF, "handoff": {"reason_code": reason, "package": package}},
            {"decision": DECISION_HANDOFF, "reason_code": reason},
        )

    return handoff


def stub_nodes(settings: RagSettings) -> dict[str, Callable[[Mapping], dict[str, Any]]]:
    """The seven nodes that are still stubs, by node name (`route` is real since S1)."""
    return {
        PRECHECK: precheck,
        CLASSIFY: classify,
        DECOMPOSE: decompose,
        RETRIEVE: retrieve,
        DRAFT: draft,
        HANDOFF: make_handoff(settings),
        DELIVER: deliver,
    }
