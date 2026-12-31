"""Run the agent: `run_agent` (invoke: wait, get the final state) and `stream_agent` (stream).

* `invoke` runs the graph to the end and returns the final state. The CLI uses it.
* `stream` with `stream_mode="updates"` yields one `{node_name: update}` item per finished node,
  while the run is still going. The UI will use it for the live timeline. Same graph, same
  result; only the delivery differs.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from rag.agents.graph import NodeFunction, build_graph
from rag.agents.state import AgentState
from rag.agents.trace import TraceEvent, new_budget
from rag.constants import REAL
from rag.settings import RagSettings


@dataclass(frozen=True)
class AgentResult:
    """What a finished run gives back: the decision, the handoff (if any), the trace, all state."""

    state: AgentState
    decision: str
    handoff: dict[str, Any] | None
    trace: list[TraceEvent]


def initial_state(case_text: str, scope: str) -> AgentState:
    """The input: the case, the scope, a round counter at 0 and a fresh budget (clock started)."""
    return {"case_text": case_text, "scope": scope, "iteration": 0, "budget": new_budget()}


def run_agent(
    case_text: str,
    *,
    scope: str = REAL,
    settings: RagSettings | None = None,
    nodes: Mapping[str, NodeFunction] | None = None,
) -> AgentResult:
    """Run the whole graph with `invoke` and return an `AgentResult`."""
    final: AgentState = build_graph(nodes, settings).invoke(initial_state(case_text, scope))
    return AgentResult(
        state=final,
        decision=final["decision"],
        handoff=final.get("handoff"),
        trace=list(final["trace"]),
    )


def stream_agent(
    case_text: str,
    *,
    scope: str = REAL,
    settings: RagSettings | None = None,
    nodes: Mapping[str, NodeFunction] | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Run the graph with `stream` and yield `(node_name, update)` as each node finishes."""
    graph = build_graph(nodes, settings)
    for chunk in graph.stream(initial_state(case_text, scope), stream_mode="updates"):
        yield from chunk.items()  # one {node: update} per step; our graph has no parallel nodes
