"""`AgentState`: the one dictionary that flows through the graph (plan section 5).

Three LangGraph ideas live in this file:

* **State** is a `TypedDict`. Every node receives the whole state and may read any field.
* A node returns only the fields it changed (a *partial update*). Fields it does not return keep
  their value. That is the answer to "what happens to fields a node does not return?".
* A **reducer** says how an update is merged into a field. Without one (`route`, `decision`, ...)
  the new value *replaces* the old. With `Annotated[list, operator.add]` the update is *added*
  to the old list, so each node returns just its own new items (`{"trace": [event]}`) and the
  list grows. We need that for `trace`, `flags` and `evidence`: they are logs, and a node that
  returned the whole list would silently erase what earlier nodes wrote.

`total=False` because the state fills up as the run advances: `classification` does not exist
before `classify` has run, so read optional fields with `state.get(...)`. The reducer fields
(`trace`, `flags`, `evidence`) are the exception: LangGraph gives them an empty list from the start.

Surprise worth knowing (langgraph 1.3): if a node returns a key that is not declared here, the
key is dropped silently, with no error. A typo in an update key therefore loses data quietly,
which is why the tests check the final state, not only that the graph ran.
"""

import operator
from typing import Annotated, Any, TypedDict

from rag.agents.trace import TraceEvent


class AgentState(TypedDict, total=False):
    # Input
    case_text: str  # the grievance as typed (never copied into the trace)
    scope: str  # `real` or `synthetic` documents; they are never mixed

    # Written by the nodes (see plan section 5 for the exact shapes)
    precheck: dict[str, Any]  # {blocked, reason, dense_top1}
    classification: dict[str, Any]  # {issue_type, fulfilment_type, ..., votes}
    confidence: dict[str, float]  # {c1}
    route: dict[str, Any]  # {families, widened}
    sub_questions: list[dict[str, Any]]  # [{id, text, facet}]
    evidence: Annotated[list[dict[str, Any]], operator.add]  # ids and scores, never text
    evidence_ok: dict[str, bool]  # sub-question id -> enough evidence?
    iteration: int  # retrieve rounds done so far
    missing_info: list[str]  # facts the seller did not state
    draft: dict[str, Any]  # claims and the `sufficiency` verdict
    decision: str  # `deliver` or `handoff` (set by the last node)
    handoff: dict[str, Any] | None  # {reason_code, package}
    flags: Annotated[list[str], operator.add]  # e.g. route_widened, gate1_shadow_fail
    trace: Annotated[list[TraceEvent], operator.add]  # one event per node that ran
    budget: dict[str, float]  # {tokens_used, wall_s, t0}: kept current by `traced`
