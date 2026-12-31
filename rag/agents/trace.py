"""The trace: one event per node that ran, printed as a table and stored as JSONL.

Why a trace at all? An agent is a program whose path changes from case to case. When an answer
looks odd, "which nodes ran, how long did each take, what did each decide?" is the first question,
and the trace answers it without a debugger. It is also what the UI timeline will show.

**Privacy rule (plan D10):** an event holds ids, scores, timings and decisions. NEVER chunk text
and never the seller's case text, so a trace file can be shared. Nodes choose what goes into
`decision` (see `note`), so keep it to small ids and numbers.

Nodes stay plain functions (state in, partial update out). The `traced` decorator wraps them from
the outside, so a node author never touches timing or the reducer.
"""

import functools
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.settings import get_settings

NOTE_KEY = "trace_note"  # reserved key a node may put in its update; `traced` removes it


@dataclass(frozen=True)
class TraceEvent:
    """What one node did: when it started (seconds since the run began), how long it took."""

    node: str
    t_start: float
    duration_s: float
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    decision: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def new_budget(clock: Callable[[], float] = time.perf_counter) -> dict[str, float]:
    """The starting `budget` of a run. `t0` is the clock reading at the start (for wall time)."""
    return {"tokens_used": 0, "wall_s": 0.0, "t0": clock()}


def note(
    update: dict[str, Any],
    decision: Mapping[str, Any] | None = None,
    *,
    llm_calls: int = 0,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> dict[str, Any]:
    """Attach trace information to a node's update (ids, scores and decisions only).

    A node cannot write the trace itself: it does not know when it started, and the trace is an
    append-only field that `traced` owns. So the node *describes* what it did here and `traced`
    turns that into the event. The reserved key is removed before LangGraph sees the update.
    """
    info = {
        "decision": dict(decision or {}),
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }
    return {**update, NOTE_KEY: info}


def traced(node_name: str, clock: Callable[[], float] = time.perf_counter) -> Callable:
    """Decorator: time a node, add one `TraceEvent` to its update, and keep `budget` current.

    The wrapped function still has the LangGraph node shape (state in, partial update out).
    `trace` is an append-only field, so returning `[event]` adds one event to the list instead of
    replacing it. `budget` is a plain field, so the new totals replace the old ones.
    """

    def decorate(node: Callable[[Mapping], Mapping]) -> Callable[[Mapping], dict[str, Any]]:
        @functools.wraps(node)  # keeps the type hints LangGraph reads from the node
        def wrapper(state: Mapping) -> dict[str, Any]:
            budget = state.get("budget") or {}
            started = clock()
            t0 = budget.get("t0", started)
            update = dict(node(state))
            finished = clock()
            info = update.pop(NOTE_KEY, {})
            tokens_in, tokens_out = info.get("tokens_in", 0), info.get("tokens_out", 0)
            update["trace"] = [
                TraceEvent(
                    node=node_name,
                    t_start=started - t0,
                    duration_s=finished - started,
                    llm_calls=info.get("llm_calls", 0),
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    decision=info.get("decision", {}),
                    flags=list(update.get("flags", [])),
                )
            ]
            update["budget"] = {
                "tokens_used": budget.get("tokens_used", 0) + tokens_in + tokens_out,
                "wall_s": finished - t0,
                "t0": t0,
            }
            return update

        return wrapper

    return decorate


def _show(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict | list | tuple):
        return json.dumps(value, separators=(",", ":"), default=str)
    return str(value)


def format_trace(events: Sequence[TraceEvent]) -> str:
    """An aligned table: node, seconds, a one-line decision summary, flags, and a total line."""
    rows = [
        (
            event.node,
            f"{event.duration_s:.2f}",
            ", ".join(f"{key}={_show(value)}" for key, value in event.decision.items()),
            ", ".join(event.flags),
        )
        for event in events
    ]
    header = ("node", "secs", "decision", "flags")
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(3)]

    def line(cells: Sequence[str]) -> str:
        padded = [cell.ljust(width) for cell, width in zip(cells, widths, strict=False)]
        return "  ".join([*padded, cells[3]]).rstrip()

    total = sum(event.duration_s for event in events)
    calls = sum(event.llm_calls for event in events)
    tokens_in = sum(event.tokens_in for event in events)
    tokens_out = sum(event.tokens_out for event in events)
    footer = (
        f"{len(events)} nodes | {total:.2f}s | {calls} LLM calls | "
        f"tokens {tokens_in} in / {tokens_out} out"
    )
    return "\n".join([line(header), *(line(row) for row in rows), footer])


def write_trace(events: Sequence[TraceEvent], path: Path | None = None) -> Path:
    """Write one JSON object per event (JSONL) and return the path.

    Without `path` the file goes to `TRACE_DIR` (default `data/cache/traces/`, gitignored), under a
    name made of the UTC time and a short random id, so two runs never overwrite each other.
    The folder is created on demand.
    """
    if path is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = get_settings().trace_dir / f"{stamp}-{uuid.uuid4().hex[:6]}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event.as_dict(), default=str) + "\n")
    return path
