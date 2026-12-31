"""The real `route` node (S1): issue type (and attributes) -> document families to search.

A node is a plain function: state in, partial update out. This one only reads
`classification` and `scope` and writes `route`; the decision itself is the pure function
`rag.agents.routing.route`, so the oracle experiment and the live agent cannot drift apart.

No LLM, no retrieval, no I/O beyond the (cached) routing file: `retrieve` (S5) is what will
turn `route.families` into a `SearchFilter(doc_families=...)`.
"""

from collections.abc import Mapping
from typing import Any

from rag.agents.routing import route
from rag.agents.trace import note
from rag.constants import REAL


def route_node(state: Mapping[str, Any]) -> dict[str, Any]:
    """Write `route = {families, widened}`; an empty `families` means "do not restrict".

    `widened` is read from an earlier `route` value so a re-run keeps the widening that the
    retrieve loop recorded (the loop, not this node, is what widens in a live run).
    """
    classification = state.get("classification") or {}
    previous = state.get("route") or {}
    decision = route(
        classification.get("issue_type"),
        state.get("scope", REAL),
        classification,  # the attributes (fulfilment_type, ...) live next to the issue type
        widened=bool(previous.get("widened")),
    )
    families = list(decision.families)
    return note(
        {"route": {"families": families, "widened": decision.widened}},
        {"families": families, "reason": decision.reason},
    )
