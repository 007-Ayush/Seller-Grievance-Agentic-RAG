"""Streaming: partial JSON progress, the answer stream, and Ollama's line-delimited replies."""

import json
from collections.abc import Iterator

import pytest

from rag.generation import FakeLLM, LLMUnavailable, OllamaProvider
from rag.generation.answer import answer_case, answer_case_stream
from rag.generation.llm import Done
from rag.generation.partial import progress
from tests.generation.test_generation import HITS, reply

FULL = json.dumps(
    {
        "claims": [
            {"text": 'First "one" \u00e9\nline.', "citations": ["C1"], "quote": "q"},
            {"text": "Second.", "citations": [], "quote": ""},
        ],
        "not_covered": ["x"],
        "missing_info": [],
    }
)
TEXTS = ['First "one" \u00e9\nline.', "Second."]


def test_progress_reads_partial_json_at_any_cut_point_and_never_raises() -> None:
    completed = 0
    for end in range(len(FULL) + 1):  # every possible chunk boundary, escapes included
        seen = progress(FULL[:end])
        assert all(TEXTS[i].startswith(c.text) for i, c in enumerate(seen.claims))
        assert seen.completed >= completed
        completed = seen.completed
    final = progress(FULL)
    assert [c.text for c in final.claims] == TEXTS and final.completed == 2
    assert not any(c.in_progress for c in final.claims)

    cut = progress('{"claims": [{"text": "Fir')
    assert [(c.text, c.in_progress) for c in cut.claims] == [("Fir", True)]
    assert progress('{"claims": [{"text": "A \\u00e').claims[0].text == "A "  # half an escape
    assert progress('{"claims": [{"text": "A \\').claims[0].text == "A "
    assert progress('{"claims": [{"text": "\\ud83d\\ude00!"}]}').claims[0].text == "\U0001f600!"
    reordered = progress('{"claims": [{"quote": "q", "citations": ["C1"], "text": "Later"')
    assert [(c.text, c.in_progress) for c in reordered.claims] == [("Later", True)]
    started = progress('{"claims": [{"text": "One", "citations": [], "quote": ""}, {"te')
    assert [(c.text, c.in_progress) for c in started.claims] == [("One", False)]
    for junk in ("", "not json", "{", '{"claims": [}', '{"claims": [{"text": 5}]}', "]]}}"):
        assert progress(junk).claims == []


def test_answer_stream_yields_deltas_then_the_same_answer_as_answer_case() -> None:
    claim = {"text": "Sourced.", "citations": ["C1"], "quote": "Rule text 1"}
    text = reply([claim])
    events = list(answer_case_stream("case", HITS, FakeLLM([text])))
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "done" and set(kinds[:-1]) == {"delta"} and len(kinds) > 3
    assert "".join(payload for kind, payload in events if kind == "delta") == text
    assert events[-1][1] == answer_case("case", HITS, FakeLLM([text]))
    assert events[-1][1].claims_supported == 1

    retried = list(answer_case_stream("case", HITS, FakeLLM(["{nope", text])))
    retry_kinds = [kind for kind, _ in retried]
    assert retry_kinds.index("retry") > retry_kinds.index("delta")
    assert retry_kinds[-1] == "done" and not retried[-1][1].failed


class FakeResponse:
    """Stands in for the HTTP response: iterates raw NDJSON lines, remembers being closed."""

    def __init__(self, lines: list[bytes]) -> None:
        self.lines = lines
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        return iter(self.lines)

    def close(self) -> None:
        self.closed = True


def test_ollama_stream_parses_ndjson_and_rejects_an_incomplete_reply() -> None:
    lines = [
        b'{"message": {"role": "assistant", "content": "Hel"}, "done": false}\n',
        b"\n",
        b'{"message": {"role": "assistant", "content": "lo"}, "done": false}\n',
        b'{"message": {"content": ""}, "done": true, "prompt_eval_count": 7, "eval_count": 2}\n',
    ]
    provider = OllamaProvider("http://127.0.0.1:1", "m", num_ctx=1, max_tokens=1, timeout_s=1)
    sent: list[dict] = []
    response = FakeResponse(lines)

    def open_response(path: str, payload: dict, model: str) -> FakeResponse:
        sent.append(payload)
        return response

    provider._open = open_response  # type: ignore[method-assign]
    events = list(provider.stream("sys", "usr", schema={"type": "object"}))
    assert [event.text for event in events[:-1]] == ["Hel", "lo"]
    assert isinstance(events[-1], Done)
    done = events[-1].result
    assert (done.text, done.prompt_tokens, done.completion_tokens) == ("Hello", 7, 2)
    assert not done.cached and response.closed
    assert sent[0]["stream"] is True and sent[0]["format"] == {"type": "object"}

    truncated = FakeResponse(lines[:1])  # connection ends before the `done` line
    provider._open = lambda path, payload, model: truncated  # type: ignore[method-assign]
    with pytest.raises(LLMUnavailable, match="before the reply was complete"):
        list(provider.stream("sys", "usr"))
    assert truncated.closed
