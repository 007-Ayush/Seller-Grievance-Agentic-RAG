"""`--auto` of the label-review tool: Rule A, Rule B, dry run, safety rules and the reporting.

The model is always a scripted fake: nothing here contacts Ollama.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import review_labels
from eval.golden import label_source_counts, parse_case
from eval.label_proposal import cached_label
from eval.review_labels import (
    CallStats,
    Proposer,
    _CountingLLM,
    auto_label,
    load_entries,
    review,
    stats,
)
from rag.agents.constants import OTHER
from rag.generation.cache import CachedLLM
from rag.generation.llm import LLMResult, LLMUnavailable
from tests.eval.test_review_labels import GUESS, read_rows, row, type_keys, write_rows


class Scripted:
    """A stand-in for the proposal model: question text -> class (or None), with a call log."""

    def __init__(self, answers: dict[str, str | None]) -> None:
        self.answers, self.asked = answers, []

    def __call__(self, question: str) -> str | None:
        self.asked.append(question)
        return self.answers[question]


ANSWERS = {
    "question of a-agree?": GUESS,  # same as the document-name guess
    "question of a-differ?": "appeal",  # the guess is `fees`
    "question of a-none?": None,  # the model gave no usable reply
}


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    golden, local = tmp_path / "golden.jsonl", tmp_path / "golden_local.jsonl"
    write_rows(
        golden,
        [
            row("a-agree"),
            row("a-differ", label="fees"),
            row("a-none", label="fees"),
            row("ab-1", expected_outcome="abstain"),
            row("hu-1", label="fees", expected_outcome="human"),
            row("hr-1", label="fees", issue_type_reviewed=True),  # a person already decided
            row("t-1", "test"),
        ],
    )
    write_rows(local, [row("final-1", "holdout2")])
    monkeypatch.setattr(review_labels, "GOLDEN_PATH", golden)
    monkeypatch.setattr(review_labels, "LOCAL_PATH", local)
    return golden, local


def use_proposer(monkeypatch: pytest.MonkeyPatch, propose, closes: list | None = None) -> None:
    closes = [] if closes is None else closes
    """Replace the real model builder (which would open the cache and the Ollama client)."""
    monkeypatch.setattr(
        review_labels,
        "_proposer",
        lambda live: Proposer(propose, lambda: closes.append(live), CallStats()),
    )


def test_rule_a_labels_abstain_and_human_cases_other_without_asking_the_model(files) -> None:
    golden, _ = files
    scripted = Scripted(ANSWERS)
    result = auto_label(load_entries("dev"), scripted)
    rows = read_rows(golden)
    for case_id in ("ab-1", "hu-1"):
        assert rows[case_id]["expected_issue_type"] == OTHER
        assert rows[case_id]["issue_type_reviewed"] is True
        assert rows[case_id]["issue_type_source"] == "auto-rule"
    assert result.labelled["auto-rule"] == 2 and result.rule_changed == 2
    assert not any(q in scripted.asked for q in ("question of ab-1?", "question of hu-1?"))


def test_rule_b_accepts_agreement_and_lists_disagreement_without_writing_it(files) -> None:
    golden, _ = files
    before = read_rows(golden)
    result = auto_label(load_entries("dev"), Scripted(ANSWERS))
    rows = read_rows(golden)
    assert rows["a-agree"]["issue_type_source"] == "auto-agreed"
    assert rows["a-agree"]["expected_issue_type"] == GUESS
    for case_id in ("a-differ", "a-none"):  # nothing is written for a disagreement
        assert rows[case_id] == before[case_id]
    assert result.labelled["auto-agreed"] == 1
    listed = {d.case_id: (d.guess, d.proposal) for d in result.disagreements}
    assert listed == {"a-differ": ("fees", "appeal"), "a-none": ("fees", None)}
    assert result.disagreements[0].question == "question of a-differ?"
    assert result.error is None


def test_human_reviewed_and_other_split_cases_are_untouched(files) -> None:
    golden, local = files
    before_golden, before_local = read_rows(golden), read_rows(local)
    scripted = Scripted(ANSWERS)
    auto_label(load_entries("dev"), scripted)
    assert "question of hr-1?" not in scripted.asked  # a reviewed case is not even asked about
    assert read_rows(golden)["hr-1"] == before_golden["hr-1"]
    assert read_rows(golden)["t-1"] == before_golden["t-1"]
    assert read_rows(local) == before_local  # holdout2 row never changes


def test_the_source_field_exists_only_on_labelled_cases(files) -> None:
    golden, _ = files
    auto_label(load_entries("dev"), Scripted(ANSWERS))
    for data in read_rows(golden).values():
        if "issue_type_source" in data:  # a source never appears without a review ...
            assert data["issue_type_reviewed"] is True
        if not data.get("issue_type_reviewed", False):  # ... and unreviewed cases have none
            assert "issue_type_source" not in data
    assert "issue_type_source" not in read_rows(golden)["hr-1"]  # an old human review stays as is


def test_a_second_auto_run_does_nothing_new(files) -> None:
    auto_label(load_entries("dev"), Scripted(ANSWERS))
    scripted = Scripted(ANSWERS)
    again = auto_label(load_entries("dev"), scripted)
    assert not again.labelled  # everything that could be labelled already is
    assert sorted(scripted.asked) == ["question of a-differ?", "question of a-none?"]


def test_dry_run_writes_nothing_but_reports_the_same_numbers(files, monkeypatch, capsys) -> None:
    golden, local = files
    before = (golden.read_bytes(), local.read_bytes())
    use_proposer(monkeypatch, Scripted(ANSWERS))
    assert review_labels.main(["--split", "dev", "--auto", "--dry-run"]) == 0
    assert (golden.read_bytes(), local.read_bytes()) == before
    out = capsys.readouterr().out
    assert (
        "DRY RUN" in out
        and "would add: 2 auto-rule (2 differ from the guess), 1 auto-agreed" in out
    )
    assert "a-differ  guess=fees  proposal=appeal" in out and "a-none" in out
    assert "proposal=(none)" in out
    assert "Model calls:" in out


def test_a_real_auto_run_prints_the_table_and_the_next_command(files, monkeypatch, capsys) -> None:
    use_proposer(monkeypatch, Scripted(ANSWERS))
    assert review_labels.main(["--split", "dev", "--auto"]) == 0
    out = capsys.readouterr().out
    assert "source" in out and "auto-rule" in out and "unreviewed" in out
    assert "Disagreements, left for you (2)" in out
    assert "uv run python -m eval.review_labels --split dev" in out


def test_auto_refuses_holdout2_before_building_the_model(files, monkeypatch, capsys) -> None:
    def fail(live):
        pytest.fail("the model must not be built for holdout2")

    monkeypatch.setattr(review_labels, "_proposer", fail)
    assert review_labels.main(["--split", "holdout2", "--auto"]) == 2
    assert "untouched" in capsys.readouterr().err


def test_dry_run_needs_auto(files, capsys) -> None:
    assert review_labels.main(["--split", "dev", "--dry-run"]) == 2
    assert "--auto" in capsys.readouterr().err


def test_a_model_failure_stops_rule_b_but_keeps_rule_a(files) -> None:
    golden, _ = files

    def failing(question: str) -> str | None:
        raise LLMUnavailable("cannot reach Ollama")

    result = auto_label(load_entries("dev"), failing)
    assert result.error == "cannot reach Ollama" and result.not_asked == 3
    assert result.labelled["auto-rule"] == 2 and not result.labelled["auto-agreed"]
    assert read_rows(golden)["ab-1"]["issue_type_source"] == "auto-rule"  # Rule A is saved
    assert "issue_type_reviewed" not in read_rows(golden)["a-agree"]


def test_failure_exit_code_and_message(files, monkeypatch, capsys) -> None:
    def failing(question: str) -> str | None:
        raise LLMUnavailable("cannot reach Ollama")

    use_proposer(monkeypatch, failing)
    assert review_labels.main(["--split", "dev", "--auto", "--dry-run"]) == 1
    assert (
        "STOPPED: the model failed (cannot reach Ollama); 3 answerable" in capsys.readouterr().out
    )


def test_the_plain_loop_afterwards_shows_only_disagreements_with_the_cached_proposal(
    files, monkeypatch, capsys
) -> None:
    use_proposer(monkeypatch, Scripted(ANSWERS))
    review_labels.main(["--split", "dev", "--auto"])
    capsys.readouterr()
    closes: list[bool] = []
    use_proposer(monkeypatch, ANSWERS.get, closes)  # the plain loop only READS cached proposals
    type_keys(monkeypatch, "q")
    review_labels.main(["--split", "dev"])
    out = capsys.readouterr().out
    assert "2 to review" in out and "1/2  a-differ" in out
    assert "Model's second opinion: appeal" in out  # shown without --propose
    assert "a-agree" not in out and "ab-1" not in out
    assert closes == [False]  # built with live=False: it never asks the model


def test_a_human_decision_on_a_disagreement_is_recorded_as_human(files, monkeypatch) -> None:
    golden, _ = files
    auto_label(load_entries("dev"), Scripted(ANSWERS))
    type_keys(monkeypatch, "2", "")  # a-differ -> appeal; a-none accepted as it is (fees)
    review(load_entries("dev"))
    rows = read_rows(golden)
    assert rows["a-differ"]["expected_issue_type"] == "appeal"
    assert rows["a-differ"]["issue_type_source"] == "human"
    assert rows["a-none"]["expected_issue_type"] == "fees"


def test_stats_count_labels_per_source(files) -> None:
    auto_label(load_entries("dev"), Scripted(ANSWERS))
    table = stats({"dev": load_entries("dev")})
    # hr-1 has no source field: an old review counts as human
    assert "  dev: human=1 auto-rule=2 auto-agreed=1 unreviewed=2" in table
    assert "label sources" in table and "holdout2: not shown" in table


def test_the_source_field_is_backward_compatible_and_validated() -> None:
    plain = row("x")
    assert parse_case({**plain, "issue_type_reviewed": True}).label_source == "human"
    assert parse_case(plain).label_source is None
    labelled = {**plain, "issue_type_reviewed": True, "issue_type_source": "auto-rule"}
    assert parse_case(labelled).to_dict() == labelled  # round trip
    assert "issue_type_source" not in parse_case(plain).to_dict()
    with pytest.raises(ValueError, match="issue_type_source"):
        parse_case({**labelled, "issue_type_source": "robot"})
    with pytest.raises(ValueError, match="needs"):
        parse_case({**plain, "issue_type_source": "human"})  # a source without a review


def test_label_source_counts() -> None:
    cases = [
        parse_case({**row("a"), "issue_type_reviewed": True}),
        parse_case({**row("b"), "issue_type_reviewed": True, "issue_type_source": "auto-agreed"}),
        parse_case(row("c")),
    ]
    assert label_source_counts(cases) == {
        "human": 1,
        "auto-rule": 0,
        "auto-agreed": 1,
        "unreviewed": 1,
    }


# --- the reply cache `peek` and the cache-only proposal ---


class CountingProvider:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system, user, *, model=None, schema=None, temperature=0.0, seed=None):
        self.calls += 1
        return LLMResult('{"issue_type": "fees"}', "fake-model", 1, 1, 0.0)


def test_peek_reads_the_cache_and_never_calls_the_provider(tmp_path: Path) -> None:
    provider = CountingProvider()
    llm = CachedLLM(provider, tmp_path / "c.sqlite", default_model="m", options={})
    assert llm.peek("s", "u") is None and provider.calls == 0  # a miss stays a miss
    llm.complete("s", "u")
    peeked = llm.peek("s", "u")
    assert peeked is not None and peeked.cached and peeked.text == '{"issue_type": "fees"}'
    assert provider.calls == 1  # the peek did not call again
    assert llm.peek("s", "u", temperature=0.7) is None  # hot calls are never cached
    off = CachedLLM(provider, tmp_path / "c.sqlite", default_model="m", options={}, read=False)
    assert off.peek("s", "u") is None
    llm.close()
    off.close()


def test_cached_label_hits_the_entry_stored_by_propose_label(tmp_path: Path) -> None:
    from eval.label_proposal import propose_label

    provider = CountingProvider()
    llm = CachedLLM(provider, tmp_path / "c.sqlite", default_model="m", options={})
    assert cached_label(llm, "what is the fee?") is None
    assert propose_label(llm, "what is the fee?") == "fees"
    assert cached_label(llm, "what is the fee?") == "fees"
    assert provider.calls == 1
    llm.close()


def test_the_counting_wrapper_tallies_live_and_cached_calls_and_models() -> None:
    results = iter(
        [SimpleNamespace(cached=False, model="m1"), SimpleNamespace(cached=True, model="m1")]
    )
    inner = SimpleNamespace(complete=lambda *a, **k: next(results))
    stats_ = CallStats()
    counting = _CountingLLM(inner, stats_)
    counting.complete("s", "u")
    counting.complete("s", "u")
    assert (stats_.calls, stats_.live, stats_.models) == (2, 1, {"m1"})
