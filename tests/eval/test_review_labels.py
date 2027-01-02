"""The label-review tool: scripted keystrokes against throw-away copies of tiny golden files."""

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import review_labels
from eval.golden import ISSUE_TYPES as GOLDEN_TYPES
from eval.golden import guess_issue_type, load_cases, parse_case
from eval.label_proposal import propose_label
from eval.review_labels import CallStats, Entry, Proposer, load_entries, review, stats
from rag.agents.constants import ISSUE_TYPE_DESCRIPTIONS, ISSUE_TYPES

DOC = "appeal-account-suspension"
GUESS = guess_issue_type(DOC)
PRIVATE = "PRIVATE-FINAL-QUESTION"


def row(case_id: str, split: str = "dev", label: str = GUESS, **extra) -> dict:
    return {
        "id": case_id,
        "question": f"question of {case_id}?",
        "expected_outcome": "answer",
        "expected_issue_type": label,
        "expected_sections": [{"doc": DOC, "section": "Step 1"}],
        "must_not_cite": [],
        "notes": "",
        "source": "seed",
        "split": split,
        "reviewed": True,
        **extra,
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_rows(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Committed-style file (dev + test seed) and local file (dev, holdout, holdout2)."""
    golden, local = tmp_path / "golden.jsonl", tmp_path / "golden_local.jsonl"
    write_rows(golden, [row("seed-d1"), row("seed-t1", "test")])
    holdout2 = {**row("final-1", "holdout2"), "question": PRIVATE}
    write_rows(local, [row("loc-d2"), row("loc-d3"), row("loc-h1", "holdout"), holdout2])
    monkeypatch.setattr(review_labels, "GOLDEN_PATH", golden)
    monkeypatch.setattr(review_labels, "LOCAL_PATH", local)
    # the plain loop reads cached proposals; never build the real model (cache + Ollama client)
    no_model = Proposer(lambda question: None, lambda: None, CallStats())
    monkeypatch.setattr(review_labels, "_proposer", lambda live: no_model)
    return golden, local


def type_keys(monkeypatch: pytest.MonkeyPatch, *keys: str) -> None:
    """Script the terminal: each `input()` returns the next key; the end of the script is EOF."""
    script = iter(keys)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(script)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", fake_input)


def run(*argv: str) -> int:
    return review_labels.main(["--split", "dev", *argv])


def test_accept_keeps_the_label_and_marks_only_reviewed_cases(files, monkeypatch) -> None:
    golden, local = files
    type_keys(monkeypatch, "", "", "")  # accept all three dev cases
    assert run() == 0
    assert read_rows(golden)["seed-d1"]["issue_type_reviewed"] is True
    assert read_rows(golden)["seed-d1"]["expected_issue_type"] == GUESS
    assert all(read_rows(local)[i]["issue_type_reviewed"] for i in ("loc-d2", "loc-d3"))
    # other splits are untouched: no flag is written for cases nobody reviewed
    assert "issue_type_reviewed" not in read_rows(golden)["seed-t1"]
    assert "issue_type_reviewed" not in read_rows(local)["loc-h1"]
    assert "issue_type_reviewed" not in read_rows(local)["final-1"]


def test_number_keys_set_the_class(files, monkeypatch) -> None:
    golden, local = files
    other_key = str(ISSUE_TYPES.index("other") + 1)  # the last number, whatever the class count
    type_keys(monkeypatch, "3", other_key, "1")
    run()
    assert read_rows(golden)["seed-d1"]["expected_issue_type"] == ISSUE_TYPES[2]
    assert read_rows(local)["loc-d2"]["expected_issue_type"] == "other"
    assert read_rows(local)["loc-d3"]["expected_issue_type"] == ISSUE_TYPES[0]


def test_the_eighth_class_has_keys_7_and_other_is_8() -> None:
    assert ISSUE_TYPES[6:] == ("selling_requirements", "other")
    assert len(ISSUE_TYPES) == 8


def test_documents_about_selling_requirements_are_guessed_as_that_class() -> None:
    assert guess_issue_type("guide__selling-privileges__2026-01-01") == "selling_requirements"
    assert guess_issue_type("terms__marketplace-terms-of-use__2024-01-01") == "selling_requirements"
    assert guess_issue_type("appeal-dispute-decision") == "appeal"  # earlier rules win, as before


def test_skip_leaves_a_case_unreviewed_and_unchanged(files, monkeypatch) -> None:
    golden, local = files
    type_keys(monkeypatch, "s", "2", "s")
    run()
    assert "issue_type_reviewed" not in read_rows(golden)["seed-d1"]
    assert read_rows(local)["loc-d2"]["issue_type_reviewed"] is True
    assert "issue_type_reviewed" not in read_rows(local)["loc-d3"]


def test_back_lets_you_change_the_previous_decision(files, monkeypatch, capsys) -> None:
    golden, _ = files
    type_keys(monkeypatch, "1", "b", "2", "q")  # decide, go back, decide again, quit
    run()
    assert read_rows(golden)["seed-d1"]["expected_issue_type"] == ISSUE_TYPES[1]
    out = capsys.readouterr().out
    assert out.count("1/3  seed-d1") == 2  # the first case was shown twice


def test_back_at_the_first_case_says_so(files, monkeypatch, capsys) -> None:
    type_keys(monkeypatch, "b", "q")
    run()
    assert "Already at the first case" in capsys.readouterr().out


def test_quit_saves_and_a_second_run_resumes_where_it_stopped(files, monkeypatch, capsys) -> None:
    golden, local = files
    type_keys(monkeypatch, "", "q")
    run()
    capsys.readouterr()
    assert read_rows(golden)["seed-d1"]["issue_type_reviewed"] is True
    type_keys(monkeypatch, "")  # then EOF: quits like `q`
    run()
    out = capsys.readouterr().out
    assert "2 to review" in out and "1/2" in out
    assert "seed-d1" not in out  # already reviewed: not shown again
    assert read_rows(local)["loc-d2"]["issue_type_reviewed"] is True
    assert "issue_type_reviewed" not in read_rows(local)["loc-d3"]


def test_redo_shows_reviewed_cases_again(files, monkeypatch, capsys) -> None:
    type_keys(monkeypatch, "", "", "")
    run()
    capsys.readouterr()
    type_keys(monkeypatch, "q")
    run("--redo")
    out = capsys.readouterr().out
    assert "3 to review" in out and "seed-d1" in out and "[reviewed]" in out


def test_unknown_key_and_help_do_not_advance(files, monkeypatch, capsys) -> None:
    type_keys(monkeypatch, "x", "?", "q")
    run()
    out = capsys.readouterr().out
    assert "Unknown key 'x'" in out
    assert out.count("1/3  seed-d1") == 1  # no new screen, only the message and the list
    for name in ISSUE_TYPES:
        assert name in out


def test_each_screen_shows_progress_question_documents_label_and_definitions(
    files, monkeypatch, capsys
) -> None:
    type_keys(monkeypatch, "q")
    run()
    out = capsys.readouterr().out
    assert "1/3" in out and "seed-d1" in out and "question of seed-d1?" in out
    assert f"{DOC} > Step 1" in out
    assert f"Current label: {GUESS}" in out and "NOT reviewed" in out
    for name, text in ISSUE_TYPE_DESCRIPTIONS.items():
        assert f"{name}: {text}" in out


def test_holdout2_is_refused_before_anything_is_read(files, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        review_labels, "load_entries", lambda split: pytest.fail("holdout2 must not be loaded")
    )
    assert review_labels.main(["--split", "holdout2"]) == 2
    err = capsys.readouterr().err
    assert "holdout2" in err and "untouched" in err and "final evaluation" in err


def test_stats_never_shows_holdout2(files, capsys) -> None:
    assert review_labels.main(["--stats"]) == 0
    out = capsys.readouterr().out
    assert "holdout2: not shown" in out and PRIVATE not in out and "final-1" not in out


def test_stats_counts_reviewed_labels_and_changes(files, capsys) -> None:
    golden, _ = files
    write_rows(
        golden,
        [
            row("seed-d1", issue_type_reviewed=True),  # confirmed
            row("seed-d2", label="other", issue_type_reviewed=True),  # changed
            row("seed-t1", "test"),
        ],
    )
    table = stats({s: load_entries(s) for s in ("dev", "test")})
    dev_line = next(line for line in table.splitlines() if line.startswith("dev"))
    assert dev_line.split()[1:4] == ["4", "2", "1"]  # cases, reviewed, changed from the guess
    assert f"{GUESS}=3" in dev_line and "other=1" in dev_line


def test_a_failed_write_leaves_the_file_intact_and_a_retry_works(
    files, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden, _ = files
    before = golden.read_bytes()

    def broken_replace(src, dst) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("eval.golden.os.replace", broken_replace)
    entry = load_entries("dev")[0]
    type_keys(monkeypatch, "2")
    with pytest.raises(OSError):
        review([entry])
    assert golden.read_bytes() == before  # the swap never happened
    assert load_cases(golden)[0].issue_type_reviewed is False
    monkeypatch.undo()
    type_keys(monkeypatch, "2")
    review([entry])
    assert load_cases(golden)[0].issue_type_reviewed is True


def test_save_keeps_the_other_cases_of_the_file(files, monkeypatch) -> None:
    golden, _ = files
    type_keys(monkeypatch, "5")
    run()
    rows = read_rows(golden)
    assert set(rows) == {"seed-d1", "seed-t1"} and rows["seed-t1"] == row("seed-t1", "test")


def test_the_flag_is_backward_compatible() -> None:
    plain = row("a")
    case = parse_case(plain)
    assert case.issue_type_reviewed is False and case.to_dict() == plain  # same bytes as before
    flagged = parse_case({**plain, "issue_type_reviewed": True})
    assert flagged.to_dict() == {**plain, "issue_type_reviewed": True}
    with pytest.raises(ValueError, match="issue_type_reviewed"):
        parse_case({**plain, "issue_type_reviewed": "yes"})


def test_the_two_issue_type_lists_agree() -> None:
    assert GOLDEN_TYPES == ISSUE_TYPES
    assert set(ISSUE_TYPE_DESCRIPTIONS) == set(ISSUE_TYPES)
    assert "dispute" in ISSUE_TYPE_DESCRIPTIONS["appeal"]  # the appeal-versus-dispute trap


# --- the optional second opinion (fake model only: no real call is ever made here) ---


class FakeLLM:
    def __init__(self, text: str) -> None:
        self.text, self.calls = text, []

    def complete(self, system, user, *, schema=None, temperature=0.0):
        self.calls.append({"user": user, "schema": schema, "temperature": temperature})
        return SimpleNamespace(text=self.text)


def test_propose_label_asks_once_at_temperature_zero_with_a_json_schema() -> None:
    llm = FakeLLM('{"issue_type": "fees"}')
    assert propose_label(llm, "what is the fee?") == "fees"
    (call,) = llm.calls
    assert call["temperature"] == 0.0 and call["user"] == "what is the fee?"
    assert call["schema"]["properties"]["issue_type"]["enum"] == list(ISSUE_TYPES)


@pytest.mark.parametrize("reply", ["not json", '{"issue_type": "made_up"}', "[1]", '{"x": 1}'])
def test_an_unusable_reply_is_no_opinion(reply) -> None:
    assert propose_label(FakeLLM(reply), "q") is None


def test_propose_shows_the_opinion_next_to_the_guess(files, monkeypatch, capsys) -> None:
    asked: list[str] = []

    def propose(question: str) -> str:
        asked.append(question)
        return "fees"

    type_keys(monkeypatch, "b", "?", "q")  # revisiting a screen must not ask the model again
    review(load_entries("dev"), propose=propose)
    out = capsys.readouterr().out
    assert "Model's second opinion: fees" in out
    assert asked == ["question of seed-d1?"]


def test_entries_remember_their_own_file(files) -> None:
    golden, local = files
    paths = {e.case.id: e.path for e in load_entries("dev")}
    assert paths == {"seed-d1": golden, "loc-d2": local, "loc-d3": local}
    assert isinstance(load_entries("dev")[0], Entry)
