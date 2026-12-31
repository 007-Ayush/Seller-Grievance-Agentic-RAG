"""`python -m eval.review`: accept, edit or skip the drafted cases, one at a time, in the terminal.

Keys: [a]ccept, [e]dit the question, [o]utcome change, [s]kip, [q]uit. With `--accept-all`
(alias `--yes`) nothing is asked: every draft with a valid outcome is accepted. Accepted cases
are appended
to `eval/golden_local.jsonl` (reviewed) and removed from `eval/drafts.jsonl` straight away, so
quitting loses nothing and running it again continues where you stopped. For cases drafted from a
chunk the source chunk text is shown here, in your terminal only.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import replace

from eval.golden import (
    DRAFTS_PATH,
    GOLDEN_PATH,
    LOCAL_PATH,
    OUTCOMES,
    Case,
    load_cases,
    write_cases,
)
from eval.metrics import ABSTAIN_LIKE
from rag.retrieval.index import IndexProblem, load_index
from rag.settings import get_settings

PROMPT = "[a]ccept  [e]dit question  [o]utcome  [s]kip  [q]uit > "


def describe(case: Case, number: int, total: int, source_text: str | None) -> str:
    lines = [
        f"\n--- {number}/{total}  {case.id}  expected: {case.expected_outcome}  "
        f"issue: {case.expected_issue_type}  split: {case.split}",
        f"Question: {case.question}",
    ]
    for locator in case.expected_sections:
        lines.append(f"  expects: {locator.doc} > {locator.section or '(any section)'}")
    if not case.expected_sections:
        lines.append("  expects: no sources (should be refused or handed to a human)")
    if source_text:
        lines.append("  source chunk (local only):")
        lines += [f"    {line}" for line in source_text.splitlines()]
    return "\n".join(lines)


def _chunk_texts(cases: list[Case]) -> dict[str, str]:
    """chunk_id -> text for the drafts that name a source chunk (empty when no index)."""
    if not any(case.source_chunk_id for case in cases):
        return {}
    try:
        index = load_index(get_settings())
    except (IndexProblem, ValueError) as exc:
        print(f"(source chunk text unavailable: {exc})")
        return {}
    return {chunk.chunk_id: chunk.text for chunk in index.chunks}


def review(
    drafts: list[Case],
    texts: dict[str, str],
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> list[Case]:
    """Walk the drafts; return the ones still unreviewed. Accepted cases are saved as they go."""
    remaining = list(drafts)
    for number, case in enumerate(drafts, start=1):
        while True:
            say(describe(case, number, len(drafts), texts.get(case.source_chunk_id or "")))
            key = ask(PROMPT).strip().lower()[:1]
            if key == "a":
                accepted = replace(case, reviewed=True, source_chunk_id=None)
                write_cases(LOCAL_PATH, [accepted], append=True)
                remaining.remove(case)
                write_cases(DRAFTS_PATH, remaining)
                break
            if key == "e":
                question = ask("New question: ").strip()
                case = replace(case, question=question or case.question)
                remaining = [case if old.id == case.id else old for old in remaining]
            elif key == "o":
                outcome = ask(f"Outcome ({'/'.join(OUTCOMES)}): ").strip().lower()
                if outcome in OUTCOMES:
                    gone = outcome in ABSTAIN_LIKE  # no sources are expected then
                    case = replace(case, expected_outcome=outcome)
                    case = replace(case, expected_sections=[] if gone else case.expected_sections)
                    remaining = [case if old.id == case.id else old for old in remaining]
            elif key == "s":
                break
            elif key == "q":
                return remaining
    return remaining


def accept_all(drafts: list[Case]) -> list[Case]:
    """Accept every draft with a valid outcome, no questions asked; return the rest.

    The checks are the schema's (a draft that parsed has a question, an outcome and locators);
    nothing is asked, so this is for owners who trust their drafts or will edit the file later.
    """
    good = [case for case in drafts if case.expected_outcome in OUTCOMES]
    write_cases(
        LOCAL_PATH,
        [replace(case, reviewed=True, source_chunk_id=None) for case in good],
        append=True,
    )
    left = [case for case in drafts if case.expected_outcome not in OUTCOMES]
    write_cases(DRAFTS_PATH, left)
    return left


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.review", description=__doc__)
    parser.add_argument(
        "--accept-all",
        "--yes",
        dest="accept_all",
        action="store_true",
        help="accept every draft with a valid outcome without asking (default: interactive)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        drafts = load_cases(DRAFTS_PATH)
        done = {case.id for case in load_cases(GOLDEN_PATH, LOCAL_PATH)}
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    pending = [case for case in drafts if case.id not in done]
    if len(pending) != len(drafts):  # idempotent: already accepted drafts are dropped
        write_cases(DRAFTS_PATH, pending)
    if not pending:
        print("No drafts to review. Make some with: python -m eval.generate_cases --n 30")
        return 0
    if args.accept_all:
        left = accept_all(pending)
    else:
        left = review(pending, _chunk_texts(pending))
        write_cases(DRAFTS_PATH, left)  # keeps edits made to skipped drafts
    print(f"\n{len(pending) - len(left)} accepted, {len(left)} still in {DRAFTS_PATH.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
