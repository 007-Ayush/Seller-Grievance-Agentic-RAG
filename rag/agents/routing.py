"""Routing: which document families may be searched for an issue type (plan section 7).

Two halves, kept apart on purpose:

* **Data** lives in `routing.yaml` (decision D6: editable without code, reviewable by the owner).
  `load_routing` reads and VALIDATES it: every issue type has a list, `other` has an empty one,
  and (when you give it the corpus' family names) every family exists in the corpus.
* **Logic** is `route`, a pure function: same inputs, same answer, no files read per call, no
  LLM, no search. That makes every rule a one-line table test, and it lets the oracle experiment
  and the real `route` node share the exact same code.

"A family" is a manifest `doc_family` (for example the name of one policy guide). Retrieval
turns the family names into allowed document ids (`rag.retrieval.families`).
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from rag.agents.constants import (
    FULFILMENT_SELLER,
    ISSUE_TYPES,
    OTHER,
    WFS_FAMILY_PREFIX,
)
from rag.constants import DOC_SCOPES, SYNTHETIC

ROUTING_PATH = Path(__file__).with_name("routing.yaml")


class RoutingError(ValueError):
    """`routing.yaml` is malformed or names something that does not exist."""


@dataclass(frozen=True)
class Routing:
    """The validated contents of `routing.yaml`."""

    routes: Mapping[str, tuple[str, ...]]  # issue type -> families (yaml order)
    synthetic_family: str  # exists in the synthetic scope only
    synthetic_issue_types: frozenset[str]  # issue types that add it in the synthetic scope

    def real_families(self) -> tuple[str, ...]:
        """Every real family any issue type refers to (first-seen order, no duplicates)."""
        return tuple(dict.fromkeys(f for families in self.routes.values() for f in families))

    def all_families(self, scope: str) -> tuple[str, ...]:
        """What widening searches: every family of the scope."""
        if scope == SYNTHETIC:
            return (*self.real_families(), self.synthetic_family)
        return self.real_families()

    def referenced_families(self) -> frozenset[str]:
        """Every family name the file mentions, the synthetic one included."""
        return frozenset((*self.real_families(), self.synthetic_family))


@dataclass(frozen=True)
class RouteDecision:
    """What `route` decided. No families means "do not restrict the search" (not "find nothing")."""

    families: tuple[str, ...]
    widened: bool
    reason: str

    @property
    def routed(self) -> bool:
        return bool(self.families)


def _family_list(raw: Any, issue_type: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
        raise RoutingError(f"routes.{issue_type} must be a list of family names")
    if len(set(raw)) != len(raw):
        raise RoutingError(f"routes.{issue_type} lists a family twice")
    return tuple(raw)


def parse_routing(data: Any, corpus_families: Collection[str] | None = None) -> Routing:
    """Validate the parsed YAML. Pass the corpus family names to also check they all exist."""
    if not isinstance(data, dict) or not isinstance(data.get("routes"), dict):
        raise RoutingError("routing file needs a `routes` mapping")
    raw_routes: dict[str, Any] = data["routes"]
    if set(raw_routes) != set(ISSUE_TYPES):
        raise RoutingError(
            f"routes must have exactly the issue types {sorted(ISSUE_TYPES)}, "
            f"got {sorted(raw_routes)}"
        )
    routes = {name: _family_list(raw_routes[name], name) for name in ISSUE_TYPES}
    if routes[OTHER]:
        raise RoutingError("routes.other must be empty: class `other` always goes to a human")
    synthetic = data.get("synthetic")
    if (
        not isinstance(synthetic, dict)
        or not isinstance(synthetic.get("family"), str)
        or not isinstance(synthetic.get("issue_types"), list)
    ):
        raise RoutingError("routing file needs `synthetic: {family: ..., issue_types: [...]}`")
    usable = set(ISSUE_TYPES) - {OTHER}
    unusable = set(synthetic["issue_types"]) - usable
    if unusable:
        raise RoutingError(f"synthetic.issue_types has unusable entries {sorted(unusable)}")
    if any(synthetic["family"] in families for families in routes.values()):
        raise RoutingError("the synthetic family must not appear in `routes` (real scope)")
    routing = Routing(routes, synthetic["family"], frozenset(synthetic["issue_types"]))
    if corpus_families is not None:
        missing = routing.referenced_families() - set(corpus_families)
        if missing:
            raise RoutingError(f"families not in the corpus manifest: {sorted(missing)}")
    return routing


def load_routing(
    path: Path | None = None, corpus_families: Collection[str] | None = None
) -> Routing:
    """Read and validate `routing.yaml` (or `path`).

    `corpus_families` (see `rag.retrieval.families.corpus_families`) switches on the check that
    every family named in the file exists. It is optional so that building the agent graph does
    not need the generated manifest file; the test suite always passes it.
    """
    path = path or ROUTING_PATH
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise RoutingError(f"{path.name} is not valid YAML: {exc}") from exc
    return parse_routing(data, corpus_families)


@lru_cache(maxsize=1)
def default_routing() -> Routing:
    """The packaged routing file, loaded once (it does not change while a process runs)."""
    return load_routing()


def route(
    issue_type: str | None,
    scope: str,
    attributes: Mapping[str, Any] | None = None,
    widened: bool = False,
    *,
    routing: Routing | None = None,
) -> RouteDecision:
    """The document families to search for this case. Pure: no I/O, no LLM.

    Rules, in order:

    1. An unknown issue type or `other` gives NO families: nothing to restrict to, and class
       `other` is stopped by GATE 1 before any search anyway.
    2. `widened=True` (a routed search came back weak, decision D7) gives EVERY family of the
       scope: a wrong classification must never make the right document unreachable.
    3. Otherwise the issue type's families. `fulfilment_type=seller_fulfilled` drops the
       `wfs-*` families (they describe a programme the seller is not in); `wfs` and `unknown`
       keep them.
    4. In the `synthetic` scope the synthetic agreement family is added for the issue types
       listed under `synthetic.issue_types` in the yaml (the loader guarantees the real routes
       never contain it, so the `real` scope never sees it). ASSUMPTION (owner to confirm): an
       agreement is relevant to suspension_termination, appeal, performance_standards, fees,
       returns_disputes and selling_requirements (an agreement is a kind of terms of use), and
       not to prohibited_products.
    """
    if scope not in DOC_SCOPES:
        raise ValueError(f"scope must be one of {DOC_SCOPES}, got {scope!r}")
    routing = routing or default_routing()
    if issue_type not in routing.routes or issue_type == OTHER:
        what = "class other" if issue_type == OTHER else f"unknown issue type {issue_type!r}"
        return RouteDecision((), False, f"{what}: no routing, a human takes it")
    if widened:
        families = routing.all_families(scope)
        return RouteDecision(families, True, f"widened: all {len(families)} families of {scope}")

    families = routing.routes[issue_type]
    reason = f"{issue_type}: {len(families)} families"
    if (attributes or {}).get("fulfilment_type") == FULFILMENT_SELLER:
        kept = tuple(f for f in families if not f.startswith(WFS_FAMILY_PREFIX))
        reason += f", seller_fulfilled drops {len(families) - len(kept)} wfs"
        families = kept
    if scope == SYNTHETIC and issue_type in routing.synthetic_issue_types:
        families = (*families, routing.synthetic_family)
        reason += f", +{routing.synthetic_family} (synthetic scope)"
    return RouteDecision(families, False, reason)
