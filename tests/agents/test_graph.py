"""The whole stub graph, end to end: every path, the loop, the reducer, the trace, stream."""

import json

import pytest

from rag.agents.constants import (
    BUDGET,
    LOW_CLASSIFICATION,
    LOW_RETRIEVAL,
    NODE_NAMES,
    OUT_OF_SCOPE,
)
from rag.agents.graph import build_graph, recursion_limit
from rag.agents.runner import run_agent, stream_agent

HAPPY = ["precheck", "classify", "route", "decompose", "retrieve", "draft", "deliver"]


def nodes_of(result) -> list[str]:
    return [event.node for event in result.trace]


def test_graph_compiles(make_settings) -> None:
    graph = build_graph(settings=make_settings())
    assert set(NODE_NAMES) <= set(graph.get_graph().nodes)


def test_unknown_node_name_is_rejected(make_settings) -> None:
    with pytest.raises(ValueError, match="unknown node names"):
        build_graph({"clasify": lambda state: {}}, make_settings())


def test_happy_path_delivers(make_settings) -> None:
    result = run_agent("any text", settings=make_settings())
    assert result.decision == "deliver"
    assert result.handoff is None
    assert nodes_of(result) == HAPPY
    assert result.state["flags"] == []
    assert result.state["iteration"] == 1
    assert [item["sub_question_id"] for item in result.state["evidence"]] == ["q1", "q2"]


@pytest.mark.parametrize(
    ("marker", "reason", "expected_nodes"),
    [
        ("[unrelated]", OUT_OF_SCOPE, ["precheck", "handoff"]),
        ("[other]", OUT_OF_SCOPE, ["precheck", "classify", "handoff"]),
        (
            "[nosuff]",
            OUT_OF_SCOPE,
            ["precheck", "classify", "route", "decompose", "retrieve", "draft", "handoff"],
        ),
    ],
)
def test_marker_paths_hand_off_with_the_right_reason(
    make_settings, marker, reason, expected_nodes
) -> None:
    result = run_agent(f"case {marker}", settings=make_settings())
    assert result.decision == "handoff"
    assert result.handoff["reason_code"] == reason
    assert nodes_of(result) == expected_nodes


def test_other_class_stops_even_when_gate1_is_enforced(make_settings) -> None:
    result = run_agent("x [other]", settings=make_settings(gate1_enforce=True))
    assert result.handoff["reason_code"] == OUT_OF_SCOPE  # not LOW_CLASSIFICATION


def test_gap_loops_until_the_round_cap_and_widens(make_settings) -> None:
    settings = make_settings()
    result = run_agent("x [gap]", settings=settings)
    assert result.handoff["reason_code"] == LOW_RETRIEVAL
    assert nodes_of(result).count("retrieve") == settings.agent_max_rounds == 3
    assert result.state["iteration"] == 3
    assert result.state["flags"] == ["route_widened"]  # recorded once, not once per round
    assert result.state["route"]["widened"] is True
    assert "draft" not in nodes_of(result)


def test_round_cap_is_a_setting(make_settings) -> None:
    result = run_agent("x [gap]", settings=make_settings(agent_max_rounds=2))
    assert nodes_of(result).count("retrieve") == 2


def test_exhausted_budget_stops_the_loop_with_budget(make_settings) -> None:
    result = run_agent("x [gap]", settings=make_settings(agent_wall_clock_s=0.0))
    assert result.handoff["reason_code"] == BUDGET
    assert nodes_of(result).count("retrieve") == 1


def test_low_c1_continues_in_shadow_mode_with_a_flag(make_settings) -> None:
    result = run_agent("x [lowc1]", settings=make_settings(gate1_enforce=False))
    assert result.decision == "deliver"
    assert result.state["flags"] == ["gate1_shadow_fail"]
    classify_event = result.trace[1]
    assert classify_event.node == "classify"
    assert classify_event.flags == ["gate1_shadow_fail"]


def test_low_c1_stops_when_enforced(make_settings) -> None:
    result = run_agent("x [lowc1]", settings=make_settings(gate1_enforce=True))
    assert result.handoff["reason_code"] == LOW_CLASSIFICATION
    assert nodes_of(result) == ["precheck", "classify", "handoff"]
    assert result.state["flags"] == []  # enforcing is a stop, not a shadow miss


def test_reducer_appends_one_event_per_executed_node(make_settings) -> None:
    for text in ("any text", "x [gap]", "x [unrelated]", "x [lowc1]"):
        updates = list(stream_agent(text, settings=make_settings()))
        result = run_agent(text, settings=make_settings())
        assert len(result.trace) == len(updates)  # none lost, none overwritten


def test_trace_never_contains_the_case_text(make_settings) -> None:
    case = "SELLER-PRIVATE-4711 my account is gone [gap]"
    result = run_agent(case, settings=make_settings())
    for event in result.trace:
        dumped = json.dumps(event.as_dict())
        assert case not in dumped
        assert "SELLER-PRIVATE-4711" not in dumped


def test_a_replacement_node_is_used_and_still_traced(make_settings) -> None:
    def real_route(state):
        return {"route": {"families": ["replacement-family"], "widened": False}}

    result = run_agent("any text", settings=make_settings(), nodes={"route": real_route})
    assert result.state["route"]["families"] == ["replacement-family"]
    assert nodes_of(result) == HAPPY  # the replacement got its trace event from build_graph


def test_stream_yields_one_update_per_node(make_settings) -> None:
    updates = list(stream_agent("any text", settings=make_settings()))
    assert [name for name, _ in updates] == HAPPY
    for _, update in updates:
        assert len(update["trace"]) == 1  # the update holds only this node's new event
    assert updates[0][1]["precheck"]["blocked"] is False


def test_recursion_limit_sits_above_the_longest_legal_path(make_settings) -> None:
    settings = make_settings(agent_max_rounds=3)
    longest_path = 6 + settings.agent_max_rounds
    assert recursion_limit(settings) > longest_path
