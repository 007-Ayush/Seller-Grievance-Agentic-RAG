"""Oracle-routing metrics and experiment logic: tiny places, fake retrieval, no index, no LLM."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import oracle
from eval.golden import Case, Locator
from eval.metrics import (
    Place,
    doc_precision_at_context,
    doc_recall_at_context,
    paired_comparison,
    routing_recall,
)
from eval.oracle import (
    ORACLE_MODE,
    Arm,
    OracleRow,
    arm_score,
    check_args,
    format_report,
    oracle_row,
    run_oracle,
    summarize,
)
from rag.agents.routing import default_routing
from rag.retrieval.families import DocRef

A1 = Place("doc-a", "Doc A", ("Intro",))
A2 = Place("doc-a", "Doc A", ("Details",))
B1 = Place("doc-b", "Doc B", ("Intro",))
C1 = Place("doc-c", "Doc C", ("Intro",))
WANTED = [Locator("doc-a", "Intro"), Locator("doc-b")]


def test_doc_precision_counts_context_chunks_from_expected_documents() -> None:
    assert doc_precision_at_context(WANTED, [A1, A2, C1]) == pytest.approx(2 / 3)
    assert doc_precision_at_context(WANTED, [A1, A1]) == 1.0  # duplicates count: it is prompt share
    assert doc_precision_at_context(WANTED, [C1]) == 0.0
    assert doc_precision_at_context(WANTED, []) is None  # no context: nothing to measure
    assert doc_precision_at_context([], [A1]) is None  # no expected documents


def test_doc_recall_counts_expected_documents_present_in_the_context() -> None:
    assert doc_recall_at_context(WANTED, [A1, A2, C1]) == 0.5  # sections are ignored
    assert doc_recall_at_context(WANTED, [C1, B1, A2]) == 1.0
    assert doc_recall_at_context(WANTED, []) == 0.0
    assert doc_recall_at_context([], [A1]) is None


def test_routing_recall_is_the_share_of_expected_documents_inside_the_routed_set() -> None:
    assert routing_recall(WANTED, [Place("doc-a", "Doc A")]) == 0.5
    assert routing_recall(WANTED, [Place("doc-a", "Doc A"), Place("doc-b", "x")]) == 1.0
    assert routing_recall(WANTED, []) == 0.0
    assert routing_recall([], [Place("doc-a", "Doc A")]) is None


def test_paired_comparison_counts_better_worse_unchanged_and_skips_missing() -> None:
    result = paired_comparison([0.2, 0.5, None, 0.7, 0.3], [0.4, 0.5, 0.9, 0.6, None])
    assert result == {"better": 1, "worse": 1, "unchanged": 1, "n": 3}
    assert paired_comparison([0.1 + 0.2], [0.3]) == {
        "better": 0,
        "worse": 0,
        "unchanged": 1,
        "n": 1,
    }
    with pytest.raises(ValueError, match="same length"):
        paired_comparison([0.1], [])


# --- the experiment, with a fake retrieval ---


def case(label: str = "appeal", outcome: str = "answer", reviewed: bool = True, **kw) -> Case:
    return Case(
        id=kw.pop("id", "c1"),
        question="a question?",
        expected_outcome=outcome,
        expected_issue_type=label,
        expected_sections=kw.pop("sections", [Locator("doc-a"), Locator("doc-b")]),
        issue_type_reviewed=reviewed,
        **kw,
    )


def hits(*places: Place) -> list:
    return [SimpleNamespace(chunk=place) for place in places]


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replace retrieval: unrouted finds mostly noise, routed finds the expected documents."""
    calls: list[dict] = []

    def retrieve(text, resources, settings, **kwargs):
        calls.append(kwargs)
        found = [A1, A2] if kwargs["doc_families"] else [C1, C1, A1]
        return SimpleNamespace(hits=hits(*found))

    monkeypatch.setattr(oracle, "retrieve", retrieve)
    monkeypatch.setattr(oracle, "place_of", lambda chunk: chunk)  # chunks are Places here
    monkeypatch.setattr(
        oracle,
        "documents_in_families",
        lambda families: [DocRef("doc-a", "fam", "real", "Doc A")],
    )
    return calls


def test_a_routed_case_runs_both_arms_with_identical_settings(fake_search) -> None:
    row = oracle_row(case("appeal"), None, SimpleNamespace(), None)
    assert row.status == "routed"
    assert row.unrouted == Arm(pytest.approx(1 / 3), 0.5)
    assert row.routed == Arm(1.0, 0.5)  # doc-b is neither found nor inside the routed set
    assert row.routing_recall == 0.5
    unrouted_call, routed_call = fake_search
    assert unrouted_call["doc_families"] is None
    assert routed_call["doc_families"] == default_routing().routes["appeal"]
    assert {k: v for k, v in unrouted_call.items() if k != "doc_families"} == {
        k: v for k, v in routed_call.items() if k != "doc_families"
    }  # same mode, scope, expansion: only the filter differs


def test_an_other_case_is_searched_once_unrouted_and_counted(fake_search) -> None:
    row = oracle_row(case("other"), None, SimpleNamespace(), None)
    assert row.status == "other" and row.routing_recall is None
    assert row.routed == row.unrouted
    assert len(fake_search) == 1 and fake_search[0]["doc_families"] is None


def test_only_answerable_cases_with_expected_documents_are_scored() -> None:
    assert oracle.is_scored(case(outcome="answer")) and oracle.is_scored(case(outcome="partial"))
    assert not oracle.is_scored(case(outcome="abstain"))
    assert not oracle.is_scored(case(outcome="human"))
    assert not oracle.is_scored(case(sections=[]))


def test_arm_score_uses_every_chunk_the_llm_would_see(monkeypatch) -> None:
    monkeypatch.setattr(oracle, "place_of", lambda chunk: chunk)
    assert arm_score(case(), hits(A1, B1, C1)) == Arm(pytest.approx(2 / 3), 1.0)


def rows() -> list[OracleRow]:
    return [
        OracleRow("a", "appeal", "routed", Arm(0.2, 0.5), Arm(0.6, 1.0), 1.0),
        OracleRow("b", "appeal", "routed", Arm(0.5, 1.0), Arm(0.4, 1.0), 0.5),
        OracleRow("c", "fees", "routed", Arm(0.3, 0.5), Arm(0.3, 0.5), 1.0),
        OracleRow("d", "other", "other", Arm(0.1, 0.0), Arm(0.1, 0.0), None),
    ]


def test_summary_averages_pairs_and_breaks_down_by_issue_type() -> None:
    summary = summarize(rows())
    assert summary["counts"] == {"routed": 3, "other": 1, "unknown": 0}
    assert summary["all_scored"]["precision_unrouted"] == pytest.approx(0.275)
    assert summary["routed_only"]["precision_routed"] == pytest.approx((0.6 + 0.4 + 0.3) / 3)
    paired = summary["routed_only"]["paired_precision"]
    assert paired == {"better": 1, "worse": 1, "unchanged": 1, "n": 3}
    assert summary["routing_recall"] == pytest.approx(2.5 / 3)
    assert set(summary["by_issue_type"]) == {"appeal", "fees"}  # `other` has no routed arm
    assert summary["by_issue_type"]["appeal"]["n"] == 2


def test_report_has_the_table_the_noise_warning_and_a_preview_banner_when_needed() -> None:
    summary = summarize(rows())
    text = format_report(summary, split="dev", cases=45, label_counts=counts(unreviewed=45))
    assert text.startswith(
        "!!! PREVIEW: 45 of 45 labels unreviewed, do not use for the decision gate"
    )
    assert "Doc precision@context" in text and "Routing recall" in text and "appeal" in text
    assert "better" in text and "worse" in text and "noise" in text and "45 cases" in text
    assert "labels: 0 human, 0 auto-agreed, 0 auto-rule, 45 unreviewed" in text  # always shown


def counts(human=0, agreed=0, rule=0, unreviewed=0) -> dict[str, int]:
    return {"human": human, "auto-agreed": agreed, "auto-rule": rule, "unreviewed": unreviewed}


def test_the_banner_goes_away_with_usable_labels_but_the_labels_line_stays() -> None:
    summary = summarize(rows())
    text = format_report(
        summary, split="dev", cases=45, label_counts=counts(human=3, agreed=20, rule=22)
    )
    assert "PREVIEW" not in text
    assert "labels: 3 human, 20 auto-agreed, 22 auto-rule, 0 unreviewed" in text
    assert text.index("labels:") < text.index("Oracle routing")  # at the top, before the table


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"retrieval_only": False}, "--retrieval-only"),
        ({"split": "holdout"}, "dev or test only"),
        ({"split": "holdout2"}, "dev or test only"),
        ({"split": "all"}, "dev or test only"),
        ({"probes": True}, "--probes"),
    ],
)
def test_the_mode_refuses_what_it_must_not_run(overrides, fragment, capsys) -> None:
    args = argparse.Namespace(
        retrieval_only=True, split="dev", probes=False, limit=None, expand=None
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    assert fragment in check_args(args)
    assert run_oracle(args) == 2 and fragment in capsys.readouterr().err


def test_valid_arguments_pass_the_check() -> None:
    args = argparse.Namespace(retrieval_only=True, split="test", probes=False)
    assert check_args(args) is None
    assert ORACLE_MODE == "agentic-oracle"


def test_the_oracle_is_not_a_normal_mode() -> None:
    from rag.constants import MODES

    assert ORACLE_MODE not in MODES


def test_a_run_prints_the_preview_banner_and_saves_labels_reviewed_false(
    fake_search, monkeypatch, capsys
) -> None:
    saved: dict = {}
    settings = SimpleNamespace(rerank_enabled=True, model_copy=lambda update: settings)
    monkeypatch.setattr(oracle, "settings_for", lambda args: settings)
    monkeypatch.setattr(oracle, "open_or_report", lambda s: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(
        oracle,
        "load_golden",
        lambda **_: [case(id="x1", reviewed=False), case(id="x2", split="test")],
    )
    monkeypatch.setattr(oracle, "write_summary", lambda summary: saved.update(summary) or Path("s"))
    args = argparse.Namespace(
        retrieval_only=True, split="dev", probes=False, limit=None, expand=None
    )
    assert run_oracle(args) == 0
    out = capsys.readouterr().out
    assert "PREVIEW: 1 of 1 labels unreviewed" in out
    assert "labels: 0 human, 0 auto-agreed, 0 auto-rule, 1 unreviewed" in out
    assert saved["labels_reviewed"] is False and saved["mode"] == ORACLE_MODE
    assert saved["label_sources"] == counts(unreviewed=1)
    assert saved["cases"] == {"in_split": 1, "scored": 1, "errors": 0}
    assert saved["settings"]["floor_enabled"] is False
    assert "a question" not in str(saved)  # aggregates only: no question text is saved
