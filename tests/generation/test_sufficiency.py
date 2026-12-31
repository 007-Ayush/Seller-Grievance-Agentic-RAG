"""Self-assessed sufficiency: parsing, suppression of claims after a 'no', and the pipeline."""

import argparse
import json

import pytest

import rag.ask as ask
import rag.retrieval.search as search
from rag.generation import FakeLLM
from rag.generation.answer import (
    ANSWER_SCHEMA,
    SUFFICIENCY_SCHEMA,
    answer_case,
    load_prompt,
    schema_for,
)
from rag.generation.partial import progress
from rag.pipeline import AskResources, result_payload, run_ask
from rag.settings import RagSettings
from tests.generation.test_generation import HITS

CLAIM = {"text": "Sourced.", "citations": ["C1"], "quote": "Rule text 1"}


def v7_reply(verdict: str, claims: list[dict] | None = None) -> str:
    return json.dumps(
        {
            "sufficiency": {"verdict": verdict, "reason": "because"},
            "claims": claims or [],
            "not_covered": ["the question"],
            "missing_info": ["a date"],
        }
    )


def test_a_no_verdict_drops_the_claims_and_old_replies_still_parse() -> None:
    answer = answer_case("case", HITS, FakeLLM([v7_reply("no", [CLAIM])]))
    assert (answer.sufficiency, answer.sufficiency_reason) == ("no", "because")
    assert answer.claims == [] and answer.missing_info == [] and answer.suppressed_claims == 1
    assert answer.not_covered == ["the question"]

    kept = answer_case("case", HITS, FakeLLM([v7_reply("no", [CLAIM])]), apply_sufficiency=False)
    assert len(kept.claims) == 1 and kept.missing_info == ["a date"] and kept.suppressed_claims == 0
    assert kept.sufficiency == "no"  # displayed, just not applied

    partly = answer_case("case", HITS, FakeLLM([v7_reply("PARTLY", [CLAIM])]))
    assert partly.sufficiency == "partly" and len(partly.claims) == 1

    old = json.dumps({"claims": [CLAIM], "not_covered": [], "missing_info": []})  # v1 to v6
    assert answer_case("case", HITS, FakeLLM([old])).sufficiency is None
    odd = json.loads(v7_reply("yes"))
    odd["sufficiency"]["verdict"] = "maybe"
    assert answer_case("case", HITS, FakeLLM([json.dumps(odd)])).sufficiency is None

    # the schema follows the prompt: only v7 asks for the verdict, and asks for it first
    assert schema_for(load_prompt("answer_v6")) is ANSWER_SCHEMA
    assert schema_for(load_prompt("answer_v7")) is SUFFICIENCY_SCHEMA
    assert next(iter(SUFFICIENCY_SCHEMA["properties"])) == "sufficiency"
    seen = progress('{"sufficiency": {"verdict": "no", "reason": "Nothing on pup')
    assert (seen.verdict, seen.reason) == ("no", "Nothing on pup") and seen.claims == []
    assert progress('{"sufficiency": {"verdict": "ye').verdict is None  # not complete yet


def test_a_model_abstention_is_reported_apart_from_the_floor_and_the_gate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Index:
        def close(self) -> None:
            pass

    monkeypatch.setattr(search, "search_with_signals", lambda *args, **kwargs: (list(HITS), None))
    settings = RagSettings(gate_enabled=False, prompt_version="answer_v7")
    llm = FakeLLM([v7_reply("no", [CLAIM])])
    resources = AskResources(provider=None, index=Index(), llm=llm)

    result = run_ask("my case", mode="hybrid", resources=resources, settings=settings)

    assert result.abstained_by_model and not result.gated and not result.floor_blocked
    assert result.answer.claims == []
    assert [hit.chunk.chunk_id for hit in result.hits] == ["c1", "c2"]
    assert result_payload(result)["abstained_by_model"] is True
    ask._print_result(result, argparse.Namespace(json=False, show_context=False))
    shown = capsys.readouterr().out
    assert "Abstained: the sources do not answer" in shown and "Title A" in shown
    assert "Answer\n" not in shown  # no claims section

    off = settings.model_copy(update={"sufficiency_abstain": False})
    llm = FakeLLM([v7_reply("no", [CLAIM])])
    resources = AskResources(provider=None, index=Index(), llm=llm)
    kept = run_ask("my case", mode="hybrid", resources=resources, settings=off)
    assert not kept.abstained_by_model and len(kept.answer.claims) == 1
    assert kept.answer.sufficiency == "no"
