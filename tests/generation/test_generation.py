"""Cited answers and the ask pipeline, with a canned LLM and tiny synthetic chunks."""

import json
from dataclasses import replace

import pytest

import rag.ask as ask
import rag.pipeline as pipeline
import rag.retrieval.search as search
from rag.chunking.fixed import chunk_fixed
from rag.chunking.models import Chunk, DocMeta
from rag.generation import FakeLLM
from rag.generation.answer import QUOTE_NOT_FOUND, RETRY_NOTE, STEP_MISMATCH, answer_case
from rag.pipeline import AskError, AskResources, run_ask
from rag.retrieval.search import Hit
from tests.chunking.builders import make_doc, para, sentences


def make_hit(rank: int, title: str, section: str, ref: str | None = None) -> Hit:
    text = f"Rule text {rank}."
    chunk = Chunk(
        chunk_id=f"c{rank}",
        doc_id=f"doc-{rank}",
        doc_title=title,
        doc_type="policy",
        scope="real",
        source_url=None,
        version="1",
        last_updated="2026-01-01",
        effective_date=None,
        section_path=[section],
        clause_ref=ref,
        parent_id=f"doc-{rank}:s",
        page_start=1,
        page_end=1,
        kind="clause",
        text=text,
        embed_text=f"{title} > {section}\n{text}",
        token_count=5,
        content_hash=f"h{rank}",
    )
    return Hit(chunk, 1.0 / rank, rank, "hybrid")


HITS = [make_hit(1, "Title A", "1. Scope", "1(a)"), make_hit(2, "Title B", "Appeals")]


def reply(claims: list[dict]) -> str:
    body = {
        "claims": claims,
        "not_covered": ["fees"],
        "missing_info": ["date"],
    }
    return json.dumps(body)


def test_invalid_citations_are_dropped_and_uncited_claims_are_flagged() -> None:
    llm = FakeLLM(
        [
            reply(
                [
                    {
                        "text": "Good claim.",
                        "citations": ["C1", "C9", "[c2]", "C1"],
                        "quote": "Rule text 1.",
                    },
                    {"text": "Invented source.", "citations": ["C7"], "quote": "x"},
                    {"text": "No source.", "citations": [], "quote": ""},
                ]
            )
        ]
    )
    answer = answer_case("case", HITS, llm)
    good, invented, none = answer.claims
    assert [c.chunk_id for c in good.citations] == ["c1", "c2"] and not good.unsupported
    assert good.citations[0].clause_ref == "1(a)" and good.citations[1].section_path == ["Appeals"]
    assert invented.citations == [] and invented.unsupported
    assert none.unsupported
    assert (answer.not_covered, answer.missing_info) == (["fees"], ["date"])


def test_quotes_are_verified_after_normalisation_against_any_cited_chunk() -> None:
    claims = [
        {"text": "a", "citations": ["C1", "C9"], "quote": "\u201cRULE   text 1\u201d,"},
        {"text": "b", "citations": ["C1"], "quote": "Rule text 2."},  # only in C2: repaired
        {"text": "c", "citations": ["C1", "C2"], "quote": "rule text 2"},
        {"text": "d", "citations": ["C1"], "quote": ""},
        {"text": "e", "citations": ["C1"], "quote": "Found nowhere."},
    ]
    answer = answer_case("case", HITS, FakeLLM([reply(claims)]))
    a, b, c, d, e = answer.claims
    assert a.quote_verified and a.problem is None and not a.citation_corrected
    assert b.quote_verified and b.citation_corrected and b.problem is None and not b.unsupported
    assert [x.chunk_id for x in b.citations] == ["c2"]  # moved from C1 to the chunk with the quote
    assert [x.chunk_id for x in b.corrected_from] == ["c1"]
    assert b.correction_note(answer.source_numbers()) == (
        "citation corrected: quote found in [2] instead of [1]"
    )
    assert c.quote_verified and not c.citation_corrected
    assert not d.quote_verified and not d.citation_corrected  # no quote: nothing to repair with
    assert e.problem == QUOTE_NOT_FOUND and e.citations[0].chunk_id == "c1"  # still flagged
    assert (answer.claims_total, answer.claims_supported, answer.citations_corrected) == (5, 3, 1)
    assert answer.citations_valid_rate == pytest.approx(6 / 7)


def test_table_row_quotes_are_checked_per_cell_and_numbers_must_match() -> None:
    row = replace(
        HITS[0].chunk,
        kind="table_row",
        text=(
            "[Performance standard | Late Shipment Rate] "
            "[Seller standard | Maintain a rate of 5% or below.]"
        ),
    )
    hits = [Hit(row, 1.0, 1, "hybrid")]
    reproduced = "Late Shipment Rate: Maintain a rate of 5% or below."
    wrong_number = (  # 10 of 11 content words match, but 7% is not in the row
        "Late Shipment Rate Performance standard Seller standard Maintain a rate of 7% or below"
    )
    claims = [
        {"text": "a", "citations": ["C1"], "quote": reproduced},
        {"text": "b", "citations": ["C1"], "quote": wrong_number},
    ]
    answer = answer_case("case", hits, FakeLLM([reply(claims)]))
    assert [claim.quote_verified for claim in answer.claims] == [True, False]
    assert answer.claims[1].problem == QUOTE_NOT_FOUND


def test_a_step_claim_must_match_the_number_in_its_cited_heading() -> None:
    step2 = make_hit(1, "Guide", "Step 2 - Plan")
    chunk = replace(step2.chunk, section_path=["Appeals", "Step 2 - Plan"])
    hits = [replace(step2, chunk=chunk)]
    quote = "Rule text 1"
    claims = [
        {"text": "Step 2: Plan.", "citations": ["C1"], "quote": quote},
        {"text": "Step 2 (additional detail): X.", "citations": ["C1"], "quote": quote},
        {"text": "Step 3: Renumbered.", "citations": ["C1"], "quote": quote},
        {"text": "Not a step.", "citations": ["C1"], "quote": quote},
    ]
    answer = answer_case("case", hits, FakeLLM([reply(claims)]))
    assert [c.step_mismatch for c in answer.claims] == [False, False, True, False]
    assert answer.claims[2].warning == STEP_MISMATCH and answer.claims[2].problem is None
    assert answer.claims_supported == 4  # a warning is not an unsupported claim
    assert "   ! " + STEP_MISMATCH in ask.format_answer(answer, "hybrid")


def test_invalid_json_is_retried_once_then_reported() -> None:
    good = reply([{"text": "Claim.", "citations": ["C1"], "quote": "Rule text 1"}])
    llm = FakeLLM(["not json at all", good])
    answer = answer_case("case", HITS, llm)
    assert not answer.failed and len(llm.calls) == 2
    assert llm.calls[1]["user"] == llm.calls[0]["user"] + RETRY_NOTE
    assert {call["temperature"] for call in llm.calls} == {0.0}
    broken = FakeLLM(["{nope"])
    failed = answer_case("case", HITS, broken)
    assert failed.failed and len(broken.calls) == 2 and failed.claims == []


def test_fixed_chunks_are_deterministic_and_overlap() -> None:
    doc = make_doc([para(sentences(60))])
    meta = DocMeta.from_parsed(doc)
    first, second = chunk_fixed(doc, meta), chunk_fixed(doc, meta)
    assert first == second and len(first) > 2
    assert all(c.chunk_id.startswith("fx:") and c.section_path == [] for c in first)
    assert all(c.kind == "text" and "fixed" in c.flags for c in first)
    overlap = 38  # words_for_tokens(50)
    for before, after in zip(first, first[1:], strict=False):
        assert before.text.split()[-overlap:] == after.text.split()[:overlap]


def test_ask_prints_cited_answer_and_skips_the_llm_without_hits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Closable:
        model_name = "fake-embedder"

        def close(self) -> None:
            pass

    found: list[Hit] = list(HITS)
    llm = FakeLLM(
        [
            reply(
                [
                    {"text": "Sourced.", "citations": ["C1"], "quote": "Rule text 1"},
                    {"text": "Unsourced.", "citations": ["C5"], "quote": "Rule text 1"},
                ]
            )
        ]
    )
    monkeypatch.setattr(pipeline, "get_embedding_provider", lambda settings: Closable())
    monkeypatch.setattr(pipeline, "load_index", lambda settings, expected_model=None: Closable())
    monkeypatch.setattr(search, "search_with_signals", lambda *args, **kwargs: (found, None))
    monkeypatch.setattr(pipeline, "get_llm", lambda settings: llm)

    assert ask.main(["my case", "--mode", "basic"]) == 0
    out = capsys.readouterr().out
    assert ask.BANNER in out and "C2  Title B > Appeals" in out
    assert "1. Sourced." in out
    assert "[1] Title A > 1. Scope [clause 1(a)] (updated 2026-01-01)" in out
    assert '   quote: "Rule text 1"' in out and "! no valid citation" in out
    assert "Not covered" in out and "claims verified 1/2" in out
    assert "mode basic | model " in out

    found.clear()
    calls_before = len(llm.calls)
    assert ask.main(["my case"]) == 0
    assert "no answer given" in capsys.readouterr().out and len(llm.calls) == calls_before


def test_run_ask_returns_the_full_result_and_leaves_shared_resources_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Index:
        closed = 0

        def close(self) -> None:
            self.closed += 1

    claim = {"text": "Sourced.", "citations": ["C1"], "quote": "Rule text 1"}
    llm = FakeLLM([reply([claim])])
    index = Index()
    monkeypatch.setattr(
        search, "search_with_signals", lambda *args, **kwargs: (list(HITS), None)
    )
    # provider is None: `close()` on it would raise, so this also proves the caller's resources
    # are not closed by run_ask. Only the Qdrant client is released (once, after retrieval).
    resources = AskResources(provider=None, index=index, llm=llm)

    result = run_ask("my case", mode="basic", resources=resources)

    assert index.closed == 1
    assert (result.mode, result.scope, result.k) == ("basic", "real", 5)
    assert [hit.chunk.chunk_id for hit in result.hits] == ["c1", "c2"] and not result.warnings
    assert result.answer.claims_supported == 1 and result.model
    assert result.usage.latency_s == result.answer.latency_s
    assert result.usage.prompt_tokens == result.answer.prompt_tokens
    assert pipeline.result_payload(result)["sources"][0]["label"] == "C1"
    with pytest.raises(AskError, match="unknown mode"):
        run_ask("my case", mode="agentic", resources=resources)
