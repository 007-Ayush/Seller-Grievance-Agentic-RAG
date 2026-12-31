"""`eval.run --retrieval-only --split dev --mode agentic-oracle`: does routing help at all?

The cheapest experiment of Step 5 (plan section 8, S1): no LLM, no classifier. For each answerable
case we run hybrid retrieval twice with identical settings:

* UNROUTED: the whole corpus, as today;
* ROUTED: only the document families of the case's EXPECTED issue type (the "oracle": a perfect
  classifier). An oracle is an upper bound: if perfect routing does not help, no real classifier
  can, and we stop before building any LLM node. A case whose label is `other` (or unusable)
  cannot be routed, so it is searched unrouted in both arms and counted as such.

What is compared (averaged over answerable cases = expected `answer` or `partial` only):

* doc precision@context: share of the chunks the LLM would see that come from an expected document;
* doc recall@context: share of the expected documents present in that context;
* routing recall: share of the expected documents INSIDE the routed family set (a ceiling).

The relevance floor is switched off in both arms: it belongs to the `precheck` node, which runs
before routing, and a family-restricted search has a lower best-similarity by construction, so
leaving it on would punish the routed arm for something the agent never does.

Only aggregate numbers are printed and saved (no question text, no chunk text).
"""

import argparse
import sys
from collections import Counter
from datetime import UTC, datetime
from typing import Any, NamedTuple

from eval.golden import (
    AUTO_AGREED_LABEL,
    AUTO_RULE_LABEL,
    DEV,
    HUMAN_LABEL,
    READ_ONLY_SKIP,
    TEST,
    UNREVIEWED,
    Case,
    label_source_counts,
    load_golden,
)
from eval.metrics import (
    ANSWERABLE,
    Place,
    doc_precision_at_context,
    doc_recall_at_context,
    mean,
    paired_comparison,
    routing_recall,
)
from eval.report import write_summary
from eval.scoring import place_of
from rag.agents.constants import OTHER
from rag.agents.routing import route
from rag.cli_common import open_or_report, settings_for
from rag.constants import DEFAULT_K, HYBRID, REAL
from rag.pipeline import AskResources, retrieve
from rag.retrieval.families import documents_in_families
from rag.retrieval.hit import Hit
from rag.settings import RagSettings

ORACLE_MODE = "agentic-oracle"
ORACLE_SPLITS = (DEV, TEST)
ROUTED, UNROUTED_OTHER, UNROUTED_UNKNOWN = "routed", "other", "unknown"
NOISE_NOTE = (
    "Dev is only {n} cases: differences under about 10 points are noise. Read the paired "
    "better/worse/unchanged counts, not just the averages."
)
CAUGHT = (RuntimeError, ValueError, OSError)  # AskError is a RuntimeError


class Arm(NamedTuple):
    """What one retrieval arm scored for one case (None = not defined for the case)."""

    precision: float | None
    recall: float | None


class OracleRow(NamedTuple):
    case_id: str
    issue_type: str
    status: str  # ROUTED, UNROUTED_OTHER or UNROUTED_UNKNOWN
    unrouted: Arm
    routed: Arm
    routing_recall: float | None  # None unless routed


def arm_score(case: Case, hits: list[Hit]) -> Arm:
    """Doc precision and recall over everything the LLM would see (expanded steps included)."""
    context = [place_of(hit.chunk) for hit in hits]
    return Arm(
        doc_precision_at_context(case.expected_sections, context),
        doc_recall_at_context(case.expected_sections, context),
    )


def is_scored(case: Case) -> bool:
    """Answerable cases that name an expected document: the population of every metric here."""
    return case.expected_outcome in ANSWERABLE and bool(case.expected_sections)


def _status(label: str, routed: bool) -> str:
    if routed:
        return ROUTED
    return UNROUTED_OTHER if label == OTHER else UNROUTED_UNKNOWN


def oracle_row(
    case: Case, resources: AskResources, settings: RagSettings, expand: str | None
) -> OracleRow:
    """Run both arms for one case; an unroutable case reuses its unrouted result for both."""
    decision = route(case.expected_issue_type, REAL)

    def search(families: tuple[str, ...] | None) -> Arm:
        found = retrieve(
            case.question,
            resources,
            settings,
            mode=HYBRID,
            scope=REAL,
            expand=expand,
            doc_families=families,
        )
        return arm_score(case, found.hits)

    unrouted = search(None)
    status = _status(case.expected_issue_type, decision.routed)
    if not decision.routed:  # same query, same filter: the arms are identical by definition
        return OracleRow(case.id, case.expected_issue_type, status, unrouted, unrouted, None)
    routed_docs = [Place(doc.doc_id, doc.title) for doc in documents_in_families(decision.families)]
    return OracleRow(
        case.id,
        case.expected_issue_type,
        status,
        unrouted,
        search(decision.families),
        routing_recall(case.expected_sections, routed_docs),
    )


def _block(rows: list[OracleRow]) -> dict[str, Any]:
    """Averages and paired counts for a group of rows (the paired part only makes sense for rows
    whose arms can differ, so callers pass routed rows when they want it)."""
    before_p, after_p = [r.unrouted.precision for r in rows], [r.routed.precision for r in rows]
    before_r, after_r = [r.unrouted.recall for r in rows], [r.routed.recall for r in rows]
    return {
        "n": len(rows),
        "precision_unrouted": mean(before_p),
        "precision_routed": mean(after_p),
        "recall_unrouted": mean(before_r),
        "recall_routed": mean(after_r),
        "paired_precision": paired_comparison(before_p, after_p),
        "paired_recall": paired_comparison(before_r, after_r),
    }


def summarize(rows: list[OracleRow]) -> dict[str, Any]:
    """The whole experiment as plain numbers (pure: rows in, dict out)."""
    routed_rows = [row for row in rows if row.status == ROUTED]
    counts = Counter(row.status for row in rows)
    return {
        "scored_cases": len(rows),
        "counts": {
            ROUTED: counts[ROUTED],
            UNROUTED_OTHER: counts[UNROUTED_OTHER],
            UNROUTED_UNKNOWN: counts[UNROUTED_UNKNOWN],
        },
        "all_scored": _block(rows),
        "routed_only": _block(routed_rows),
        "routing_recall": mean(row.routing_recall for row in routed_rows),
        "by_issue_type": {
            issue: _block([row for row in routed_rows if row.issue_type == issue])
            for issue in sorted({row.issue_type for row in routed_rows})
        },
    }


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _delta(before: float | None, after: float | None) -> str:
    return "-" if before is None or after is None else f"{(after - before) * 100:+.1f} pp"


def _paired(block: dict[str, Any]) -> str:
    def one(name: str) -> str:
        pair = block[f"paired_{name}"]
        return f"{name} {pair['better']} better / {pair['worse']} worse / {pair['unchanged']} same"

    return f"{one('precision')};  {one('recall')}"


def labels_line(label_counts: dict[str, int]) -> str:
    """One line saying who vouches for the issue-type labels of the split (always printed)."""
    c = label_counts
    return (
        f"labels: {c[HUMAN_LABEL]} human, {c[AUTO_AGREED_LABEL]} auto-agreed, "
        f"{c[AUTO_RULE_LABEL]} auto-rule, {c[UNREVIEWED]} unreviewed"
    )


def format_report(
    summary: dict[str, Any], *, split: str, cases: int, label_counts: dict[str, int]
) -> str:
    """The comparison table printed at the end of a run.

    The PREVIEW banner appears only while some label is not usable (unreviewed); the `labels:`
    line is always there so a reader sees how much of the result rests on automatic labels.
    """
    lines = []
    unreviewed = label_counts[UNREVIEWED]
    if unreviewed:
        lines.append(
            f"!!! PREVIEW: {unreviewed} of {cases} labels unreviewed, do not use for the "
            "decision gate !!!"
        )
    lines.append(labels_line(label_counts))
    counts = summary["counts"]
    everyone, routed = summary["all_scored"], summary["routed_only"]
    lines += [
        f"Oracle routing (retrieval only, hybrid, split {split}): {summary['scored_cases']} "
        f"scored cases (answerable with an expected document) of {cases}.",
        f"Cases: routed {counts[ROUTED]}, unrouted because class `other` {counts[UNROUTED_OTHER]}, "
        f"unrouted because label unusable {counts[UNROUTED_UNKNOWN]}.",
        "",
        f"{'':<34}{'unrouted':>10}{'routed':>10}{'change':>11}",
    ]
    for title, block in (
        ("ALL scored cases", everyone),
        ("ROUTED cases only (the oracle could act)", routed),
    ):
        lines.append(f"{title} (n={block['n']})")
        for metric in ("precision", "recall"):
            before, after = block[f"{metric}_unrouted"], block[f"{metric}_routed"]
            label = f"  Doc {metric}@context"
            lines.append(
                f"{label:<34}{_pct(before):>10}{_pct(after):>10}{_delta(before, after):>11}"
            )
    lines += [
        f"Routing recall (expected docs inside the routed set): {_pct(summary['routing_recall'])}"
        f" (n={routed['n']})",
        f"Paired, routed cases: {_paired(routed)}",
        "H1 check (plan.md: precision up by 5 pp or more, and no case loses recall): precision "
        f"{_delta(everyone['precision_unrouted'], everyone['precision_routed'])} over all scored "
        f"cases; {routed['paired_recall']['worse']} routed cases lose doc recall.",
        "",
        "Per issue type (routed cases): n | precision unrouted -> routed | recall same",
    ]
    for issue, block in summary["by_issue_type"].items():
        lines.append(
            f"  {issue:<24}{block['n']:>3} | "
            f"{_pct(block['precision_unrouted'])} -> {_pct(block['precision_routed'])} | "
            f"{_pct(block['recall_unrouted'])} -> {_pct(block['recall_routed'])}"
        )
    lines += ["", NOISE_NOTE.format(n=cases)]
    return "\n".join(lines)


def check_args(args: argparse.Namespace) -> str | None:
    """Why this mode cannot run with these arguments (None when it can)."""
    if not args.retrieval_only:
        return f"--mode {ORACLE_MODE} needs --retrieval-only (it never calls the LLM)"
    if args.split not in ORACLE_SPLITS:
        return (
            f"--mode {ORACLE_MODE} runs on dev or test only (holdout and holdout2 are reserved "
            "for the final evaluations)"
        )
    if args.probes:
        return f"--probes does not apply to --mode {ORACLE_MODE}"
    return None


def run_oracle(args: argparse.Namespace) -> int:
    """The `agentic-oracle` mode of `eval.run`; returns the process exit code."""
    problem = check_args(args)
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    try:
        cases = [
            case for case in load_golden(skip_splits=READ_ONLY_SKIP) if case.split == args.split
        ]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cases = cases[: args.limit] if args.limit else cases
    if not cases:
        print(f"error: no cases in split {args.split!r}", file=sys.stderr)
        return 2
    settings = settings_for(args).model_copy(update={"retrieval_floor_enabled": False})
    scored = [case for case in cases if is_scored(case)]
    label_counts = label_source_counts(cases)
    unreviewed = label_counts[UNREVIEWED]
    print(f"Oracle experiment on {args.split}: {len(scored)} scored cases of {len(cases)}.")
    resources = open_or_report(settings)
    if resources is None:
        return 1
    rows: list[OracleRow] = []
    errors = 0
    try:
        for number, case in enumerate(scored, start=1):
            print(f"[oracle] {number}/{len(scored)} {case.id}", file=sys.stderr)
            try:
                rows.append(oracle_row(case, resources, settings, args.expand))
            except CAUGHT as exc:
                errors += 1
                print(f"[oracle] {case.id}: ERROR {exc}", file=sys.stderr)
    finally:
        resources.close()
    summary = summarize(rows)
    print(
        "\n" + format_report(summary, split=args.split, cases=len(cases), label_counts=label_counts)
    )
    if errors:
        print(f"Errors (not counted): {errors}.")
    saved = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": ORACLE_MODE,
        "split": args.split,
        "labels_reviewed": unreviewed == 0,
        "labels_unreviewed": unreviewed,
        "label_sources": label_counts,
        "settings": {
            "retrieval_only": True,
            "k": DEFAULT_K[HYBRID],
            "expand": args.expand,
            "rerank_enabled": settings.rerank_enabled,
            "floor_enabled": False,
            "scope": REAL,
        },
        "cases": {"in_split": len(cases), "scored": len(scored), "errors": errors},
        "oracle": summary,
    }
    print(f"\nSummary saved to {write_summary(saved)}")
    return 1 if scored and errors == len(scored) else 0
