"""Seed questions for the demo's example dropdown, read from `eval/seed_questions.md`."""

from pathlib import Path

SEED_PATH = Path(__file__).resolve().parents[1] / "eval" / "seed_questions.md"

# Used only when the seed file is missing or has no table.
FALLBACK_EXAMPLES = [
    "My account was suspended. What can I do?",
    "What is the required Late Shipment Rate to keep my account in good standing?",
    "My listing was removed. Why, and what can I do?",
]


# Generic (not corpus-derived) question the conservative gate catches (see docs/ask.md).
OUT_OF_SCOPE_EXAMPLE = (
    "I'm trying to figure out how to set up payroll for my small business. What are the best "
    "practices for handling employee taxes and direct deposits?"
)
OUT_OF_SCOPE_LABEL = "Out of scope (should abstain): "


def parse_seed_questions(markdown: str) -> list[str]:
    """The question column of every numbered row in the markdown table (`| 1 | question | ...`)."""
    questions = []
    for line in markdown.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].isdigit():
            questions.append(cells[1])
    return questions


def example_choices(path: Path = SEED_PATH) -> list[str]:
    """The dropdown entries: the seed questions plus one clearly out-of-scope showcase."""
    return [*load_examples(path), OUT_OF_SCOPE_EXAMPLE]


def example_label(question: str) -> str:
    """What the dropdown shows for an entry (the showcase is labelled, the rest are truncated)."""
    if question == OUT_OF_SCOPE_EXAMPLE:
        return (OUT_OF_SCOPE_LABEL + question)[:90]
    return question[:70] or "Choose an example..."


def load_examples(path: Path = SEED_PATH) -> list[str]:
    try:
        questions = parse_seed_questions(path.read_text(encoding="utf-8"))
    except OSError:
        questions = []
    return questions or FALLBACK_EXAMPLES
