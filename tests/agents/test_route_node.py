"""The real `route` node: state in, partial update out; and its place in the graph."""

from rag.agents.nodes.route import route_node
from rag.agents.routing import default_routing
from rag.agents.runner import run_agent
from rag.agents.trace import NOTE_KEY


def test_node_routes_by_issue_type_and_attributes() -> None:
    state = {
        "classification": {"issue_type": "fees", "fulfilment_type": "seller_fulfilled"},
        "scope": "real",
    }
    update = route_node(state)
    expected = [f for f in default_routing().routes["fees"] if not f.startswith("wfs-")]
    assert update["route"] == {"families": expected, "widened": False}
    assert update["route"]["families"]  # seller-fulfilled fees still have documents
    assert update[NOTE_KEY]["decision"]["reason"]  # the decision explains itself in the trace


def test_node_leaves_other_unrouted_and_touches_only_route() -> None:
    update = route_node({"classification": {"issue_type": "other"}, "scope": "real"})
    assert update["route"] == {"families": [], "widened": False}
    assert set(update) == {"route", NOTE_KEY}  # nothing else is written


def test_node_keeps_a_widening_recorded_earlier() -> None:
    state = {
        "classification": {"issue_type": "appeal"},
        "scope": "real",
        "route": {"widened": True},
    }
    update = route_node(state)
    assert update["route"]["widened"] is True
    assert set(update["route"]["families"]) == set(default_routing().all_families("real"))


def test_graph_runs_the_real_route_node_by_default(make_settings) -> None:
    result = run_agent("any text", settings=make_settings())  # the classify stub says: appeal
    assert result.state["route"] == {
        "families": list(default_routing().routes["appeal"]),
        "widened": False,
    }
    route_event = next(event for event in result.trace if event.node == "route")
    assert route_event.decision["families"] == result.state["route"]["families"]
    assert "stub-family-a" not in str(result.state["route"])


def test_graph_synthetic_scope_adds_the_agreement_family(make_settings) -> None:
    result = run_agent("any text", settings=make_settings(), scope="synthetic")
    assert default_routing().synthetic_family in result.state["route"]["families"]


def test_widening_still_sets_the_flag_with_the_real_route_node(make_settings) -> None:
    result = run_agent("x [gap]", settings=make_settings())
    assert result.state["flags"] == ["route_widened"]
    assert result.state["route"]["widened"] is True


def test_other_class_never_reaches_route(make_settings) -> None:
    result = run_agent("x [other]", settings=make_settings())
    assert "route" not in [event.node for event in result.trace]
