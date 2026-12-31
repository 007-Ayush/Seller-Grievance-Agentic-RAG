"""`python -m eval.review_labels --split dev`: confirm or fix each case's `expected_issue_type`.

Why: the labels in the golden set were GUESSED from the source document's name
(`eval.golden.guess_issue_type`), not judged by a person. Routing experiments (plan E1, E2) are
only as good as these labels, so the owner reviews them once, here.

Per case the tool shows the question, the expected documents (so you can judge the topic), the
current label and whether it was already reviewed. Keys:

    Enter  accept the current label        1-7  set that class (the numbers are listed)
    s      skip (stays unreviewed)         b    back to the previous case
    ?      show the class definitions      q    quit (nothing is lost)

Every decision is saved at once (atomic rewrite of the file the case lives in), so quitting or a
crash loses nothing and running the tool again continues where you stopped. Reviewed cases are
skipped unless you pass `--redo`. `--stats` summarises progress; `--propose` adds a second opinion
from the local model (one cached, temperature-0 call per case).

`--auto` labels what can be labelled safely and leaves only the disagreements for you:

    Rule A (no LLM)  an expected outcome of `abstain` or `human` means class `other`.
    Rule B (1 call)  for answerable cases the local model proposes a class (temperature 0, cached);
                     if it AGREES with the document-name guess the label is accepted, otherwise
                     the case stays unreviewed and is listed. `--dry-run` writes nothing.

Each label records who vouches for it (`issue_type_source`: human, auto-rule, auto-agreed). Cases a
person already reviewed are never touched. The plain loop afterwards shows only the still
unreviewed cases, with the cached model proposal next to the guess.

The tool refuses `holdout2`: that split stays untouched until the one final evaluation.
"""

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

from eval.golden import (
    AUTO_AGREED_LABEL,
    AUTO_RULE_LABEL,
    DEV,
    GOLDEN_PATH,
    HOLDOUT,
    HOLDOUT2,
    HUMAN_LABEL,
    LABEL_SOURCES,
    LOCAL_PATH,
    READ_ONLY_SKIP,
    TEST,
    UNREVIEWED,
    Case,
    guess_issue_type,
    label_source_counts,
    load_cases,
    replace_cases,
)
from eval.metrics import ABSTAIN_LIKE, ANSWERABLE
from rag.agents.constants import ISSUE_TYPE_DESCRIPTIONS, ISSUE_TYPES, OTHER
from rag.generation.llm import LLMUnavailable

REVIEWABLE_SPLITS = (DEV, TEST, HOLDOUT)
HOLDOUT2_REFUSAL = (
    "error: holdout2 stays untouched until the final evaluation (plan.md, section 11): "
    "its cases are not shown, counted or relabelled by this tool."
)
PROMPT = "[Enter]=accept  1-7=set class  s=skip  b=back  ?=definitions  q=quit > "


@dataclass
class Entry:
    """A case together with the golden file it lives in (that file is rewritten on a decision)."""

    case: Case
    path: Path


@dataclass
class Session:
    """What happened in one run of the loop (printed at the end)."""

    accepted: int = 0
    changed: int = 0
    skipped: int = 0


def golden_paths() -> tuple[Path, ...]:
    """The golden files, read from the module globals at call time (tests point them at copies)."""
    return GOLDEN_PATH, LOCAL_PATH


def load_entries(split: str) -> list[Entry]:
    """Every case of `split`, in file order, each with the path of its own file."""
    return [
        Entry(case, path)
        for path in golden_paths()
        for case in load_cases(path, skip_splits=READ_ONLY_SKIP)
        if case.split == split
    ]


def save(path: Path, case: Case) -> None:
    """Replace the line of `case` (matched by id) in `path`; every other line stays byte-identical.

    `replace_cases` edits the file at line level and swaps it in atomically (`<file>.tmp` then
    `os.replace`), so an interrupted save leaves the old file intact, and holdout2 rows (and the
    formatting of every other case) are never parsed, re-serialised or changed. It takes the new
    case as an argument (not an `Entry`) so the caller updates its own copy only AFTER the save
    worked. Every writer of this tool (a decision, `--redo`, resume, `--auto`) ends up here.
    """
    replace_cases(path, {case.id: case})


def guess_of(case: Case) -> str:
    """What the generator would have guessed: from the first expected document, else `other`.

    The generator guessed from the SOURCE chunk's document id; the first expected locator names
    that same document, so the two agree for drafted cases. Hand-written seed cases were never
    guessed, so a "change" on a seed means "differs from the document-name rule".
    """
    return guess_issue_type(case.expected_sections[0].doc) if case.expected_sections else "other"


def definitions() -> str:
    """The numbered class list with its one-line definitions."""
    return "\n".join(
        f"  {number}  {name}: {ISSUE_TYPE_DESCRIPTIONS[name]}"
        for number, name in enumerate(ISSUE_TYPES, start=1)
    )


def describe(entry: Entry, number: int, total: int, proposal: str | None, propose: bool) -> str:
    """The screen for one case."""
    case = entry.case
    status = "reviewed" if case.issue_type_reviewed else "NOT reviewed (auto-guessed)"
    lines = [
        f"\n--- {number}/{total}  {case.id}  split: {case.split}  outcome: {case.expected_outcome}",
        f"Question: {case.question}",
    ]
    lines += [
        f"  expects: {loc.doc} > {loc.section or '(any section)'}" for loc in case.expected_sections
    ]
    if not case.expected_sections:
        lines.append("  expects: no sources (out of scope, or should go to a human)")
    lines.append(f"Current label: {case.expected_issue_type}   [{status}]")
    if propose:
        lines.append(f"Model's second opinion: {proposal or '(none)'}")
    lines.append(definitions())
    return "\n".join(lines)


def _set_label(entry: Entry, label: str, source: str, *, write: bool = True) -> bool:
    """Record `label` as vouched for by `source`; True when it differs from the old label.

    The file is saved first and memory updated only if the save worked. `write=False` (a dry
    run) leaves both the file and the entry alone.
    """
    changed = label != entry.case.expected_issue_type
    if write:
        updated = replace(
            entry.case,
            expected_issue_type=label,
            issue_type_reviewed=True,
            issue_type_source=source,
        )
        save(entry.path, updated)
        entry.case = updated
    return changed


def _decide(entry: Entry, label: str, session: Session) -> None:
    """A person's decision: saved at once, counted for the end-of-run summary."""
    session.changed += _set_label(entry, label, HUMAN_LABEL)
    session.accepted += 1


def review(
    entries: list[Entry],
    *,
    redo: bool = False,
    propose: Callable[[str], str | None] | None = None,
    ask: Callable[[str], str] | None = None,
    say: Callable[[str], None] = print,
) -> Session:
    """Walk the cases that still need a decision; every decision is saved immediately.

    `propose` (question -> label or None) is only passed with `--propose`; the model is asked
    when a case is first shown and its answer is remembered for the session. `ask` defaults to
    the builtin `input`, looked up at call time (so a test can replace it).
    """
    ask = ask or input
    queue = [entry for entry in entries if redo or not entry.case.issue_type_reviewed]
    session = Session()
    opinions: dict[str, str | None] = {}
    position, redraw = 0, True
    while position < len(queue):
        entry = queue[position]
        if redraw:
            if propose and entry.case.id not in opinions:
                opinions[entry.case.id] = propose(entry.case.question)
            say(
                describe(
                    entry,
                    position + 1,
                    len(queue),
                    opinions.get(entry.case.id),
                    propose is not None,
                )
            )
        redraw = True
        try:
            key = ask(PROMPT).strip().lower()
        except EOFError:  # input closed (a pipe, Ctrl-D): same as `q`, nothing is lost
            key = "q"
        if key == "q":
            break
        if key == "" or (key.isdigit() and 1 <= int(key) <= len(ISSUE_TYPES)):
            label = entry.case.expected_issue_type if key == "" else ISSUE_TYPES[int(key) - 1]
            _decide(entry, label, session)
            position += 1
        elif key == "s":
            session.skipped += 1
            position += 1
        elif key == "b":
            if position == 0:
                say("Already at the first case.")
            position = max(0, position - 1)
        elif key == "?":
            say(definitions())
            redraw = False
        else:
            say(f"Unknown key {key!r}.")
            redraw = False
    return session


def stats(entries_by_split: dict[str, list[Entry]]) -> str:
    """Progress per split: reviewed count, label distribution and how many labels changed."""
    lines = ["split      cases  reviewed  changed-from-guess  labels (all cases)"]
    for split, entries in entries_by_split.items():
        reviewed = [e.case for e in entries if e.case.issue_type_reviewed]
        changed = sum(case.expected_issue_type != guess_of(case) for case in reviewed)
        labels = Counter(e.case.expected_issue_type for e in entries)
        shown = ", ".join(f"{name}={labels[name]}" for name in ISSUE_TYPES if labels[name])
        lines.append(f"{split:<9} {len(entries):>6} {len(reviewed):>9} {changed:>19}  {shown}")
    lines.append("label sources (who vouches for the label):")
    for split, entries in entries_by_split.items():
        counts = label_source_counts([e.case for e in entries])
        shown = " ".join(f"{name}={counts[name]}" for name in (*LABEL_SOURCES, UNREVIEWED))
        lines.append(f"  {split}: {shown}")
    lines.append(
        f"{HOLDOUT2}: not shown (untouched until the final evaluation).\n"
        "changed-from-guess: reviewed labels that differ from the document-name guess."
    )
    return "\n".join(lines)


# --- --auto: label what can be labelled safely, leave the disagreements to the human ---


@dataclass(frozen=True)
class Disagreement:
    """An answerable case where the model's proposal differs from the document-name guess."""

    case_id: str
    guess: str
    proposal: str | None  # None: the model gave no usable answer
    question: str


@dataclass
class AutoResult:
    """What one `--auto` run did (or, with `--dry-run`, would do)."""

    labelled: Counter[str] = field(default_factory=Counter)  # new labels by source
    rule_changed: int = 0  # Rule A labels that differ from the document-name guess
    disagreements: list[Disagreement] = field(default_factory=list)
    not_asked: int = 0  # answerable cases left unasked because the model failed
    error: str | None = None


def auto_label(
    entries: list[Entry], propose: Callable[[str], str | None], *, dry_run: bool = False
) -> AutoResult:
    """Label what can be labelled safely; every label is saved at once unless `dry_run`.

    Two passes, cheapest first, so a model outage still leaves all of Rule A done:

    * Rule A (no LLM): an expected outcome of abstain or human is class `other`, whatever the
      document-name guess says (there is no answer document to guess from).
    * Rule B (one cached call each): for answerable cases the model proposes a class. Two
      independent opinions (document name and model) that agree are safe to use; a
      disagreement is exactly where a person is worth their time, so it is only listed.

    Cases that already have a label (any source) are never touched. A failing model call stops
    Rule B (no retries, no other model): `error` says why and `not_asked` how many are left.
    """
    result = AutoResult()
    todo = [entry for entry in entries if not entry.case.issue_type_reviewed]
    for entry in todo:  # Rule A
        if entry.case.expected_outcome in ABSTAIN_LIKE:
            result.rule_changed += _set_label(entry, OTHER, AUTO_RULE_LABEL, write=not dry_run)
            result.labelled[AUTO_RULE_LABEL] += 1
    answerable = [e for e in todo if e.case.expected_outcome in ANSWERABLE]
    for done, entry in enumerate(answerable):  # Rule B
        guess = entry.case.expected_issue_type
        try:
            proposal = propose(entry.case.question)
        except LLMUnavailable as exc:
            result.error, result.not_asked = str(exc), len(answerable) - done
            break
        if proposal == guess:
            _set_label(entry, guess, AUTO_AGREED_LABEL, write=not dry_run)
            result.labelled[AUTO_AGREED_LABEL] += 1
        else:
            question = entry.case.question
            result.disagreements.append(Disagreement(entry.case.id, guess, proposal, question))
    return result


def format_auto(result: AutoResult, before: dict[str, int], *, split: str, dry_run: bool) -> str:
    """The table of labels per source (before and after this run) and the disagreements."""
    after = dict(before)
    for source, count in result.labelled.items():
        after[source] += count
        after[UNREVIEWED] -= count
    verb = "would add" if dry_run else "added"
    lines = [
        f"Auto labels for {split}" + (" (DRY RUN: nothing written)" if dry_run else ""),
        f"{'source':<14}{'before':>8}{'this run':>10}{'after':>8}",
    ]
    for name in (*LABEL_SOURCES, UNREVIEWED):
        added = result.labelled[name] if name != UNREVIEWED else -sum(result.labelled.values())
        lines.append(f"{name:<14}{before[name]:>8}{added:>+10}{after[name]:>8}")
    lines.append(
        f"{verb}: {result.labelled[AUTO_RULE_LABEL]} auto-rule ({result.rule_changed} differ from "
        f"the guess), {result.labelled[AUTO_AGREED_LABEL]} auto-agreed."
    )
    if result.error:
        lines.append(
            f"STOPPED: the model failed ({result.error}); {result.not_asked} answerable cases "
            "were not asked."
        )
    lines.append(f"Disagreements, left for you ({len(result.disagreements)}):")
    for item in result.disagreements:
        snippet = item.question if len(item.question) <= 90 else item.question[:87] + "..."
        lines.append(
            f"  {item.case_id}  guess={item.guess}  proposal={item.proposal or '(none)'}  "
            f'"{snippet}"'
        )
    return "\n".join(lines)


class CallStats:
    """What the model calls of one run cost: how many, how many were live, which model."""

    def __init__(self) -> None:
        self.calls = 0
        self.live = 0
        self.models: set[str] = set()


class _CountingLLM:
    """Forwards `complete` to the real (cached) provider and tallies the results."""

    def __init__(self, llm: Any, stats: CallStats) -> None:
        self._llm, self._stats = llm, stats

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        result = self._llm.complete(*args, **kwargs)
        self._stats.calls += 1
        self._stats.live += not result.cached
        self._stats.models.add(result.model)
        return result


class Proposer(NamedTuple):
    propose: Callable[[str], str | None]
    close: Callable[[], None]
    stats: CallStats


def _proposer(live: bool) -> Proposer:
    """The model behind the reply cache. Only built on demand.

    `live=True` asks the model on a cache miss (`--propose`, `--auto`). `live=False` only reads
    what an earlier run stored and never contacts the model, which is what the plain review loop
    uses to show proposals for free.
    """
    from eval.label_proposal import cached_label, propose_label
    from rag.generation import get_llm
    from rag.settings import get_settings

    llm = get_llm(get_settings())
    stats = CallStats()
    if live:
        counting = _CountingLLM(llm, stats)
        return Proposer(lambda question: propose_label(counting, question), llm.close, stats)
    return Proposer(lambda question: cached_label(llm, question), llm.close, stats)


def _forgiving(propose: Callable[[str], str | None]) -> Callable[[str], str | None]:
    """For the interactive loop: an unreachable model means "no opinion", said once."""
    down = False

    def safe(question: str) -> str | None:
        nonlocal down
        if down:
            return None
        try:
            return propose(question)
        except LLMUnavailable as exc:
            down = True
            print(f"(no second opinions from now on: {exc})", file=sys.stderr)
            return None

    return safe


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.review_labels", description=__doc__)
    parser.add_argument("--split", choices=[*REVIEWABLE_SPLITS, HOLDOUT2], default=None)
    parser.add_argument("--redo", action="store_true", help="also revisit reviewed cases")
    parser.add_argument(
        "--propose",
        action="store_true",
        help="ask the local model for a second opinion on cases without a cached one",
    )
    parser.add_argument("--stats", action="store_true", help="print review progress and exit")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="label abstain/human cases `other` and accept answerable labels the model agrees "
        "with; list the disagreements",
    )
    parser.add_argument("--dry-run", action="store_true", help="with --auto: write nothing")
    return parser


def _run_auto(split: str, *, dry_run: bool) -> int:
    entries = load_entries(split)
    before = label_source_counts([entry.case for entry in entries])
    proposer = _proposer(live=True)
    started = time.perf_counter()
    try:
        result = auto_label(entries, proposer.propose, dry_run=dry_run)
    finally:
        proposer.close()
    print(format_auto(result, before, split=split, dry_run=dry_run))
    stats = proposer.stats
    models = ", ".join(sorted(stats.models)) or "none called"
    print(
        f"Model calls: {stats.calls} ({stats.live} live, {stats.calls - stats.live} cached), "
        f"model: {models}, {time.perf_counter() - started:.0f}s."
    )
    if not dry_run and result.disagreements:
        print(f"Review the rest with: uv run python -m eval.review_labels --split {split}")
    return 1 if result.error else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.split == HOLDOUT2:
        print(HOLDOUT2_REFUSAL, file=sys.stderr)
        return 2
    if args.stats:
        print(stats({split: load_entries(split) for split in REVIEWABLE_SPLITS}))
        return 0
    if args.split is None:
        print(
            "error: choose a split: --split dev (or test, holdout), or use --stats",
            file=sys.stderr,
        )
        return 2
    if args.dry_run and not args.auto:
        print("error: --dry-run only goes with --auto", file=sys.stderr)
        return 2
    if args.auto:
        return _run_auto(args.split, dry_run=args.dry_run)
    entries = load_entries(args.split)
    todo = sum(args.redo or not e.case.issue_type_reviewed for e in entries)
    print(f"{len(entries)} cases in {args.split}; {todo} to review.")
    proposer = _proposer(live=args.propose)
    propose = _forgiving(proposer.propose) if args.propose else proposer.propose
    try:
        session = review(entries, redo=args.redo, propose=propose)
    finally:
        proposer.close()
    print(
        f"\nDone: {session.accepted} decided ({session.changed} labels changed), "
        f"{session.skipped} skipped. Progress is saved; run again to continue."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
