"""Routing: the pure `route` rules (table-driven), the yaml validation and the packaged file."""

from copy import deepcopy
from typing import Any

import pytest

from rag.agents.constants import ISSUE_TYPES
from rag.agents.routing import (
    RouteDecision,
    RoutingError,
    default_routing,
    load_routing,
    parse_routing,
    route,
)
from rag.retrieval.families import ManifestMissing, families_by_scope

MINI: dict[str, Any] = {
    "routes": {
        "suspension_termination": ["s1", "wfs-x", "s2"],
        "appeal": ["ap"],
        "performance_standards": ["p"],
        "prohibited_products": ["pp"],
        "fees": ["f", "wfs-fee"],
        "returns_disputes": ["r"],
        "selling_requirements": ["sr"],
        "other": [],
    },
    "synthetic": {
        "family": "syn",
        "issue_types": ["suspension_termination", "fees", "selling_requirements"],
    },
}
ALL_REAL = ("s1", "wfs-x", "s2", "ap", "p", "pp", "f", "wfs-fee", "r", "sr")


def mini_route(*args: Any, **kwargs: Any) -> RouteDecision:
    return route(*args, routing=parse_routing(MINI), **kwargs)


SELLER = {"fulfilment_type": "seller_fulfilled"}
WFS = {"fulfilment_type": "wfs"}
NOT_STATED = {"fulfilment_type": "unknown"}
SUSPENSION = ("s1", "wfs-x", "s2")


@pytest.mark.parametrize(
    ("issue", "scope", "attributes", "widened", "families", "was_widened"),
    [
        ("other", "real", None, False, (), False),  # class other: nothing to route
        ("zzz", "real", None, False, (), False),  # unknown issue type
        (None, "real", None, False, (), False),
        ("other", "real", None, True, (), False),  # widening cannot rescue "no class"
        ("suspension_termination", "real", None, False, SUSPENSION, False),
        ("suspension_termination", "real", SELLER, False, ("s1", "s2"), False),
        ("suspension_termination", "real", WFS, False, SUSPENSION, False),
        ("suspension_termination", "real", NOT_STATED, False, SUSPENSION, False),
        ("fees", "real", SELLER, False, ("f",), False),
        ("suspension_termination", "synthetic", None, False, (*SUSPENSION, "syn"), False),
        ("appeal", "synthetic", None, False, ("ap",), False),  # not listed: no agreement added
        ("selling_requirements", "real", None, False, ("sr",), False),
        ("selling_requirements", "synthetic", None, False, ("sr", "syn"), False),
        ("suspension_termination", "synthetic", SELLER, False, ("s1", "s2", "syn"), False),
        ("suspension_termination", "real", None, True, ALL_REAL, True),  # widened: whole scope
        ("appeal", "real", SELLER, True, ALL_REAL, True),
        ("appeal", "synthetic", None, True, (*ALL_REAL, "syn"), True),
    ],
)
def test_route_rules(issue, scope, attributes, widened, families, was_widened) -> None:
    decision = mini_route(issue, scope, attributes, widened)
    assert decision.families == families
    assert decision.widened is was_widened
    assert decision.routed is bool(families)
    assert decision.reason  # every decision explains itself in the trace


def test_the_real_scope_never_contains_the_synthetic_family() -> None:
    for issue in ISSUE_TYPES:
        for widened in (False, True):
            assert "syn" not in mini_route(issue, "real", None, widened).families


def test_scope_must_be_concrete() -> None:
    with pytest.raises(ValueError, match="scope"):
        mini_route("appeal", "all")


def test_route_is_pure() -> None:
    attributes = {"fulfilment_type": "seller_fulfilled"}
    first = mini_route("suspension_termination", "real", attributes)
    assert mini_route("suspension_termination", "real", attributes) == first
    assert attributes == {"fulfilment_type": "seller_fulfilled"}  # input untouched


def _broken(change) -> dict[str, Any]:
    data = deepcopy(MINI)
    change(data)
    return data


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["routes"].pop("fees"), "exactly the issue types"),
        (lambda d: d["routes"].update(extra=["x"]), "exactly the issue types"),
        (lambda d: d["routes"].update(other=["x"]), "must be empty"),
        (lambda d: d["routes"].update(fees="not-a-list"), "list of family names"),
        (lambda d: d["routes"].update(fees=["f", "f"]), "twice"),
        (lambda d: d["routes"].update(fees=["f", "syn"]), "must not appear"),
        (lambda d: d["synthetic"].update(issue_types=["other"]), "unusable"),
        (lambda d: d.pop("synthetic"), "synthetic"),
        (lambda d: d.pop("routes"), "routes"),
    ],
)
def test_malformed_routing_is_rejected(change, message) -> None:
    with pytest.raises(RoutingError, match=message):
        parse_routing(_broken(change))


def test_unknown_corpus_families_are_reported_by_name() -> None:
    corpus = {"s1", "s2", "wfs-x", "ap", "p", "pp", "f", "wfs-fee", "sr", "syn"}  # no "r"
    with pytest.raises(RoutingError, match=r"\['r'\]"):
        parse_routing(MINI, corpus)
    parse_routing(MINI, corpus | {"r"})


def test_the_packaged_file_is_well_formed() -> None:
    routing = load_routing()
    assert default_routing() == routing  # the cached copy is the same data
    assert set(routing.routes) == set(ISSUE_TYPES)
    assert routing.routes["other"] == ()
    assert all(routing.routes[issue] for issue in ISSUE_TYPES if issue != "other")
    assert "acme-seller-agreement" not in routing.real_families()


def test_the_packaged_file_matches_the_corpus_manifest() -> None:
    """Every family named in routing.yaml exists, and every real family is reachable.

    UNVERIFIED are family names that are in the draft but not in the manifest. They are listed
    in the failure message (and printed) instead of being guessed: an unverified name is a
    decision for the owner, not for a test.
    """
    try:
        by_scope = families_by_scope()
    except ManifestMissing:
        pytest.skip("data/cache/manifest.json is generated, not committed: run rag.corpus manifest")
    routing = default_routing()
    corpus = frozenset().union(*by_scope.values())
    unverified = sorted(routing.referenced_families() - corpus)
    unreferenced = sorted(by_scope["real"] - set(routing.real_families()))
    print(f"UNVERIFIED families in routing.yaml: {unverified}")
    print(f"Real corpus families not referenced by any issue type: {unreferenced}")
    load_routing(corpus_families=corpus)  # the loader's own check agrees
    assert unverified == []
    assert unreferenced == []  # widening searches the routed union, so a gap would hide a document
    assert routing.synthetic_family in by_scope["synthetic"]
