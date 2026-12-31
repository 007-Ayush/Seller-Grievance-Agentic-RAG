"""`python -m eval.calibrate_gate [--split dev|all|test|holdout] [--no-rerank]`: gate thresholds.

Retrieval only, no LLM. For every case of the split it computes the hybrid retrieval signals (the
same code path as `rag.ask`, reranker included unless `--no-rerank`), groups the cases by expected
outcome (answer + partial = 'answerable', abstain + human = 'abstain') and prints the value
ranges per group and the AUC of each signal. The rerank signals are shown for information only:
the gate rule uses `dense_top1` and `idf_coverage` and nothing else.

The gate is deliberately CONSERVATIVE (see docs/evaluation.md). The proposed thresholds are the
largest 2-decimal values (with a 0.01 margin) below the lowest value any ANSWERABLE case in the
split has, so no answerable case is gated. That is the only fitting done: there is no search for a
better trade-off, and nothing is tuned against abstain cases.

- `--split dev` / `--split all` (dev + test, test is contaminated) propose thresholds and show
  what they catch.
- `--split holdout` (or `test`) only EVALUATES the rule frozen in the settings (`GATE_*`).

Per split it prints abstain recall and false-abstain rate of the proposed and of the current
(settings) rule, and the ids of the expected-abstain cases that are caught or missed. Question
texts are printed only for missed expected-abstain cases (generated or hand-written, never corpus
text).
"""

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median

from eval.golden import (
    DEV,
    HOLDOUT,
    READ_ONLY_SKIP,
    SPLIT_ALL,
    TEST,
    TUNING_SPLITS,
    Case,
    load_golden,
)
from eval.metrics import ABSTAIN_LIKE, ANSWERABLE
from eval.run import SCOPE
from rag.cli_common import add_rerank_flag, error_exit, settings_for
from rag.constants import HYBRID
from rag.gate import decide
from rag.pipeline import AskError, open_resources, retrieve
from rag.retrieval.signals import RetrievalSignals
from rag.settings import RagSettings

SIGNALS = (
    "dense_top1",
    "dense_top3_mean",
    "bm25_top1_norm",
    "idf_coverage",
    "rerank_top1",  # information only: never part of the gate rule
    "rerank_top3_mean",
)
GATE_SETTINGS = {"dense_top1": "GATE_DENSE_MIN", "idf_coverage": "GATE_COVERAGE_MIN"}
MARGIN = 0.01  # the proposed threshold is this far below the lowest answerable value
QUANTILES = (0.0, 0.05, 0.10, 0.25, 0.50)  # of the answerable group: thresholds shown

Rule = dict[str, float]  # signal -> threshold; a case is gated when any signal is below its own
Gate = Callable[["Scored"], bool]


@dataclass(frozen=True)
class Scored:
    case: Case
    signals: RetrievalSignals

    @property
    def answerable(self) -> bool:
        return self.case.expected_outcome in ANSWERABLE

    @property
    def abstain(self) -> bool:
        return self.case.expected_outcome in ABSTAIN_LIKE


def auc(high: Sequence[float], low: Sequence[float]) -> float | None:
    """P(a value from `high` is above a value from `low`), ties counting half.

    The rank-sum (Mann-Whitney) form: rank all values together (ties share the average rank), then
    AUC = (sum of the ranks of `high` - n(n+1)/2) / (n * m). 1.0 = perfect separation, 0.5 = none.
    """
    if not high or not low:
        return None
    pooled = sorted((value, group) for group, values in enumerate((high, low)) for value in values)
    rank_sum, position = 0.0, 0
    while position < len(pooled):
        end = position
        while end < len(pooled) and pooled[end][0] == pooled[position][0]:
            end += 1
        average_rank = (position + 1 + end) / 2  # 1-based ranks position+1 .. end
        rank_sum += average_rank * sum(group == 0 for _, group in pooled[position:end])
        position = end
    n, m = len(high), len(low)
    return (rank_sum - n * (n + 1) / 2) / (n * m)


def value(row: Scored, signal: str) -> float:
    return float(getattr(row.signals, signal))


def rule_gate(rule: Rule) -> Gate:
    return lambda row: any(value(row, signal) < limit for signal, limit in rule.items())


def settings_gate(settings: RagSettings) -> Gate:
    """The rule frozen in the settings (what the product does)."""
    return lambda row: decide(row.signals, settings).abstain


def conservative_rule(rows: Sequence[Scored]) -> Rule:
    """Thresholds just below the lowest answerable value of each gate signal (2 decimals).

    `floor(min * 100) / 100 - MARGIN`, so the lowest answerable case passes with a margin of at
    least 0.01. Empty when there is no answerable case.
    """
    answerable = [row for row in rows if row.answerable]
    if not answerable:
        return {}
    rule = {}
    for signal in GATE_SETTINGS:
        lowest = round(min(value(r, signal) for r in answerable), 6)
        rule[signal] = round(math.floor(lowest * 100) / 100 - MARGIN, 2)
    return rule


def rates(rows: Sequence[Scored], gate: Gate) -> tuple[float | None, float | None]:
    """(abstain recall, false-abstain rate) of `gate` over `rows`; None for an empty group."""
    abstain = [gate(r) for r in rows if r.abstain]
    answerable = [gate(r) for r in rows if r.answerable]
    return (
        sum(abstain) / len(abstain) if abstain else None,
        sum(answerable) / len(answerable) if answerable else None,
    )


def quantile(values: Sequence[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def _pct(share: float | None) -> str:
    return "-" if share is None else f"{share * 100:.0f}%"


def present_signals(rows: Sequence[Scored]) -> list[str]:
    """The signals every row has (the rerank ones are missing when the reranker was off)."""
    return [s for s in SIGNALS if all(getattr(r.signals, s) is not None for r in rows)]


def print_signal_table(rows: Sequence[Scored]) -> None:
    answerable = [r for r in rows if r.answerable]
    abstain = [r for r in rows if r.abstain]
    print(f"\nSignals on {len(rows)} cases: {len(answerable)} answerable, {len(abstain)} abstain")
    header = f"{'signal':<17}{'group':<11}{'min':>8}{'median':>8}{'max':>8}"
    print(header + "   AUC (answerable > abstain)")
    shown = present_signals(rows)
    for signal in shown:
        high = [value(r, signal) for r in answerable]
        low = [value(r, signal) for r in abstain]
        score = auc(high, low)
        for name, values in (("answerable", high), ("abstain", low)):
            if values:
                extra = f"   {score:.3f}" if name == "answerable" and score is not None else ""
                print(
                    f"{signal:<17}{name:<11}{min(values):>8.2f}{median(values):>8.2f}"
                    f"{max(values):>8.2f}{extra}"
                )
    print("\nThreshold table (a case is gated when the signal is BELOW the threshold):")
    for signal in (s for s in shown if s in GATE_SETTINGS):
        values = [value(r, signal) for r in answerable]
        if not values:
            continue
        print(f"  {signal}")
        for share in QUANTILES:
            limit = round(quantile(values, share), 2)
            recall, false_abstain = rates(rows, rule_gate({signal: limit}))
            print(
                f"    < {limit:<8.2f} abstain recall {_pct(recall):>4}   "
                f"false-abstain {_pct(false_abstain):>4}   (answerable quantile {share:.0%})"
            )


def describe_rule(rule: Rule) -> str:
    return " OR ".join(f"{signal} < {limit}" for signal, limit in rule.items())


def settings_line(rule: Rule) -> str:
    return " ".join(f"{GATE_SETTINGS[signal]}={limit}" for signal, limit in rule.items())


def print_min_values(rows: Sequence[Scored]) -> None:
    """The lowest answerable value of each gate signal per split (the evidence for the bound)."""
    groups = {name: [r for r in rows if r.case.split == name] for name in TUNING_SPLITS}
    for signal in GATE_SETTINGS:
        parts = [
            f"{name} {min(value(r, signal) for r in part if r.answerable):.4f}"
            for name, part in groups.items()
            if any(r.answerable for r in part)
        ]
        overall = min(value(r, signal) for r in rows if r.answerable)
        print(f"  lowest answerable {signal}: {', '.join(parts)}; overall {overall:.4f}")


def report_rule(title: str, rows: Sequence[Scored], gate: Gate) -> None:
    """Recall and false-abstain per split present in `rows` and overall; ids of the caught cases."""
    names = list(dict.fromkeys(r.case.split for r in rows))
    for label, part in [(n, [r for r in rows if r.case.split == n]) for n in names] + [
        ("overall", list(rows))
    ]:
        if label == "overall" and len(names) == 1:
            continue
        recall, false_abstain = rates(part, gate)
        print(
            f"  {title} on {label}: abstain recall {_pct(recall)} "
            f"(n={sum(r.abstain for r in part)}), false-abstain {_pct(false_abstain)} "
            f"(n={sum(r.answerable for r in part)})"
        )
    caught = [r.case.id for r in rows if r.abstain and gate(r)]
    missed = [r for r in rows if r.abstain and not gate(r)]
    wrong = [r.case.id for r in rows if r.answerable and gate(r)]
    print(f"  {title}: expected-abstain cases CAUGHT ({len(caught)}): {', '.join(caught) or '-'}")
    print(f"  {title}: answerable cases wrongly gated ({len(wrong)}): {', '.join(wrong) or '-'}")
    print(f"  {title}: expected-abstain cases NOT caught ({len(missed)}):")
    for row in missed:
        print(
            f"    {row.case.id} | dense {row.signals.dense_top1:.2f} "
            f"coverage {row.signals.idf_coverage:.2f} | {row.case.question}"
        )


def collect(cases: Sequence[Case], settings: RagSettings) -> list[Scored]:
    resources = open_resources(settings)
    try:
        found = []
        for number, case in enumerate(cases, start=1):
            print(f"[{number}/{len(cases)}] {case.id}", file=sys.stderr)
            got = retrieve(case.question, resources, settings, mode=HYBRID, scope=SCOPE)
            for note in got.warnings:
                print(f"warning: {note}", file=sys.stderr)
            if got.signals is not None:
                found.append(Scored(case, got.signals))
        return found
    finally:
        resources.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.calibrate_gate", description=__doc__)
    parser.add_argument("--split", choices=[DEV, SPLIT_ALL, TEST, HOLDOUT], default=DEV)
    add_rerank_flag(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # the gate is calibrated on the raw signals of every case: the relevance floor (which comes
    # before the gate and would hide the signals of a blocked case) is always off here
    settings = settings_for(args).model_copy(update={"retrieval_floor_enabled": False})
    proposing = args.split in (DEV, SPLIT_ALL)
    wanted = TUNING_SPLITS if args.split == SPLIT_ALL else (args.split,)
    cases = [
        c
        for c in load_golden(skip_splits=READ_ONLY_SKIP)
        if c.split in wanted and c.expected_outcome in ABSTAIN_LIKE + ANSWERABLE
    ]
    try:
        rows = collect(cases, settings)
    except AskError as exc:
        return error_exit(exc)
    if args.split == SPLIT_ALL:
        print("!!! --split all includes the contaminated TEST split: only the conservative bound")
        print("!!! (below the lowest answerable value) is derived from it, nothing is optimised.")
    model = settings.rerank_model if settings.rerank_enabled else "-"
    print(
        f"Split {args.split}: {len(rows)} cases; "
        f"rerank {'on' if settings.rerank_enabled else 'off'} ({model})."
    )
    print_signal_table(rows)
    if proposing:
        proposed = conservative_rule(rows)
        print("\nConservative bound (no answerable case in this split is gated):")
        print_min_values(rows)
        print(f"  proposed: abstain if {describe_rule(proposed)}")
        print(f"  settings: {settings_line(proposed)}")
        report_rule("proposed", rows, rule_gate(proposed))
    current = {"dense_top1": settings.gate_dense_min, "idf_coverage": settings.gate_coverage_min}
    print(f"\nCurrent settings rule: abstain if {describe_rule(current)}")
    report_rule("current", rows, settings_gate(settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
