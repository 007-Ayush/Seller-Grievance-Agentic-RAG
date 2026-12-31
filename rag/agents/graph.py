"""`build_graph`: wire the nodes into the LangGraph state machine of plan section 6.

Read this file top to bottom to see the whole agent: the nodes, the fixed edges, the conditional
edges and the one loop. The recipe is always the same five calls on a `StateGraph`:

    graph = StateGraph(AgentState)             # 1. the state schema (with its reducers)
    graph.add_node(name, function)             # 2. one call per node
    graph.add_edge(START, PRECHECK)            # 3. fixed edges: "after A always run B"
    graph.add_conditional_edges(src, f, [...]) # 4. choices: f(state) returns the next node's name
    compiled = graph.compile()                 # 5. freeze it into something runnable

`compile()` checks the wiring (unknown node names, a missing entry point) and returns an object
with `invoke` (run to the end, give the final state) and `stream` (yield one update per node).
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from rag.agents.constants import (
    CLASSIFY,
    DECOMPOSE,
    DELIVER,
    DRAFT,
    HANDOFF,
    NODE_NAMES,
    PRECHECK,
    RETRIEVE,
    ROUTE,
)
from rag.agents.gates import (
    after_classify,
    after_draft,
    after_precheck,
    after_retrieve,
    record_gate1_shadow,
)
from rag.agents.nodes.route import route_node
from rag.agents.nodes.stubs import stub_nodes
from rag.agents.state import AgentState
from rag.agents.trace import traced
from rag.settings import RagSettings, get_settings

NodeFunction = Callable[[Mapping[str, Any]], Mapping[str, Any]]

# The longest legal path is 6 fixed nodes plus one retrieve per round; the rest is slack.
_RECURSION_SLACK = 4


def recursion_limit(settings: RagSettings) -> int:
    """LangGraph's hard stop on graph steps: a safety net BEHIND our own round cap.

    Our loop already stops after `agent_max_rounds` (see `gates.stop_reason`). This limit only
    matters if a future bug makes an edge always point backwards. LangGraph's own default is
    10007 steps, far too many for a loop that calls an LLM.
    """
    return settings.agent_max_rounds + 6 + _RECURSION_SLACK


def build_graph(
    nodes: Mapping[str, NodeFunction] | None = None, settings: RagSettings | None = None
):
    """Compile the agent graph.

    `nodes` replaces nodes by name (for example `{"classify": real_classify}`). The defaults are
    the real `route` node (S1) and stubs for everything else; that is how S2 to S6 swap in the real
    nodes one at a time. Pass PLAIN functions (state in, partial update out): this function adds
    the tracing around them.
    """
    settings = settings or get_settings()
    unknown = set(nodes or {}) - set(NODE_NAMES)
    if unknown:
        raise ValueError(f"unknown node names: {sorted(unknown)}; expected {NODE_NAMES}")
    chosen = {**stub_nodes(settings), ROUTE: route_node, **(nodes or {})}
    chosen[CLASSIFY] = record_gate1_shadow(chosen[CLASSIFY], settings)

    graph = StateGraph(AgentState)
    for name in NODE_NAMES:
        graph.add_node(name, traced(name)(chosen[name]))

    graph.add_edge(START, PRECHECK)
    # `partial` fixes the settings, because LangGraph calls an edge function with the state only.
    graph.add_conditional_edges(
        PRECHECK, partial(after_precheck, settings=settings), [CLASSIFY, HANDOFF]
    )
    graph.add_conditional_edges(
        CLASSIFY, partial(after_classify, settings=settings), [ROUTE, HANDOFF]
    )
    graph.add_edge(ROUTE, DECOMPOSE)
    graph.add_edge(DECOMPOSE, RETRIEVE)
    graph.add_conditional_edges(
        RETRIEVE, partial(after_retrieve, settings=settings), [RETRIEVE, DRAFT, HANDOFF]
    )  # RETRIEVE listed as its own target: that is the loop
    graph.add_conditional_edges(DRAFT, partial(after_draft, settings=settings), [DELIVER, HANDOFF])
    graph.add_edge(DELIVER, END)
    graph.add_edge(HANDOFF, END)  # every handoff ends the run

    return graph.compile().with_config(recursion_limit=recursion_limit(settings))
