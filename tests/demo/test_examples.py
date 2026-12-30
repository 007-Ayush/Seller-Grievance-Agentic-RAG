"""The demo's example dropdown reads the seed questions from the markdown table."""

from pathlib import Path

from demo.examples import (
    FALLBACK_EXAMPLES,
    OUT_OF_SCOPE_EXAMPLE,
    example_choices,
    example_label,
    load_examples,
    parse_seed_questions,
)


def test_seed_markdown_table_yields_the_fourteen_questions_and_missing_file_falls_back() -> None:
    questions = load_examples()
    assert len(questions) == 14
    assert questions[0].startswith("A customer return dispute was decided against me")
    assert questions[11].startswith("My listing was removed")
    assert questions[12].startswith("How do I reverify an account")
    assert questions[-1].startswith("Can indian seller sell")
    assert all(question and "|" not in question for question in questions)
    table = "| # | Question |\n|---|---|\n| 1 | First? | x |\n| 2 | Second? | y |\nnot a row"
    assert parse_seed_questions(table) == ["First?", "Second?"]
    assert load_examples(Path("does-not-exist.md")) == FALLBACK_EXAMPLES
    choices = example_choices()
    assert choices[:-1] == questions and choices[-1] == OUT_OF_SCOPE_EXAMPLE
    assert example_label(OUT_OF_SCOPE_EXAMPLE).startswith("Out of scope (should abstain): ")
    assert not example_label(questions[0]).startswith("Out of scope")
