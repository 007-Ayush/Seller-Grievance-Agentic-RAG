"""The agentic mode of `python -m rag.ask`: run the agent graph and print what it did."""

from rag.agents.constants import DECISION_HANDOFF
from rag.agents.runner import AgentResult, run_agent
from rag.agents.trace import format_trace, write_trace
from rag.pipeline import BANNER
from rag.settings import RagSettings

# Remove this line when the stubs are gone (end of S6): until then the output is not real.
SKELETON_NOTE = "S0 skeleton: every node is a stub (no LLM, no retrieval), the values are fake."


def format_decision(result: AgentResult) -> str:
    """`deliver`, or `handoff` with its reason code."""
    if result.decision == DECISION_HANDOFF and result.handoff:
        return f"Decision: {result.decision} (reason {result.handoff['reason_code']})"
    return f"Decision: {result.decision}"


def run_agentic_cli(case: str, *, scope: str, settings: RagSettings, write: bool) -> int:
    """Run the agent on `case`, print the trace table and the decision; `write` saves the JSONL."""
    result = run_agent(case, scope=scope, settings=settings)
    print(
        f"{BANNER}\n\n{SKELETON_NOTE}\n\n{format_trace(result.trace)}\n\n{format_decision(result)}"
    )
    if write:
        print(f"Trace written to {write_trace(result.trace)}")
    return 0
