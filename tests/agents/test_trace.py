"""`traced`, `format_trace` and `write_trace` on their own, with a fake clock."""

import json

from rag.agents.trace import TraceEvent, format_trace, new_budget, note, traced, write_trace


class FakeClock:
    """Each call moves time forward by one second."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_traced_adds_one_event_and_removes_the_note() -> None:
    clock = FakeClock()

    @traced("route", clock=clock)
    def node(state):
        return note(
            {"route": {"families": ["f"]}}, {"n": 1}, llm_calls=2, tokens_in=30, tokens_out=5
        )

    update = node({"budget": new_budget(clock)})
    assert set(update) == {"route", "trace", "budget"}  # the reserved note key is gone
    (event,) = update["trace"]
    assert (event.node, event.llm_calls, event.tokens_in, event.tokens_out) == ("route", 2, 30, 5)
    assert event.decision == {"n": 1}
    assert event.duration_s == 1.0  # one fake second between start and finish
    assert event.t_start == 1.0  # the budget clock started one tick before the node
    assert update["budget"]["tokens_used"] == 35
    assert update["budget"]["wall_s"] == 2.0


def test_traced_copies_the_nodes_flags_into_the_event() -> None:
    @traced("retrieve")
    def node(state):
        return {"flags": ["route_widened"]}

    update = node({})
    assert update["trace"][0].flags == ["route_widened"]
    assert update["flags"] == ["route_widened"]  # still returned: the reducer appends it


def test_budget_accumulates_across_nodes() -> None:
    @traced("a")
    def node(state):
        return note({}, tokens_in=10)

    first = node({"budget": new_budget()})
    second = node({"budget": first["budget"]})
    assert second["budget"]["tokens_used"] == 20
    assert second["budget"]["t0"] == first["budget"]["t0"]  # the run start never moves


def test_format_trace_is_an_aligned_table() -> None:
    events = [
        TraceEvent("precheck", 0.0, 0.5, decision={"blocked": False}),
        TraceEvent("classify", 0.5, 1.25, 4, 100, 10, {"c1": 0.83}, ["gate1_shadow_fail"]),
    ]
    lines = format_trace(events).splitlines()
    assert lines[0].split() == ["node", "secs", "decision", "flags"]
    assert lines[1].startswith("precheck  0.50  blocked=False")
    assert "c1=0.83" in lines[2] and lines[2].endswith("gate1_shadow_fail")
    assert lines[2].index("1.25") == lines[1].index("0.50")  # columns line up
    assert lines[-1] == "2 nodes | 1.75s | 4 LLM calls | tokens 100 in / 10 out"


def test_write_trace_writes_one_json_line_per_event(tmp_path) -> None:
    events = [TraceEvent("a", 0.0, 0.1), TraceEvent("b", 0.1, 0.2, decision={"x": 1})]
    path = write_trace(events, tmp_path / "deep" / "run.jsonl")  # folders are created on demand
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["node"] for row in rows] == ["a", "b"]
    assert rows[1]["decision"] == {"x": 1}


def test_write_trace_default_folder_comes_from_settings(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "default-traces"))
    first = write_trace([TraceEvent("a", 0.0, 0.1)])
    second = write_trace([TraceEvent("a", 0.0, 0.1)])
    assert first.parent == tmp_path / "default-traces"
    assert first != second  # two runs never overwrite each other
