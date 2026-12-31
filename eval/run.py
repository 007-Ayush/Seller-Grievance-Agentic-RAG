"""`python -m eval.run`: score basic (A) and hybrid (B) retrieval and answers on the golden set.

Retrieval uses `rag.pipeline.retrieve` and answers `rag.pipeline.run_ask`, the same code as
`rag.ask`, so a score describes what the product does. Retrieval is scored at document level
(works for both chunkings), section level (hybrid only: fixed chunks have no sections) and by text
overlap with the source chunk of drafted cases (see `eval.metrics`). Only aggregate numbers are
saved (`eval/results/`); per-case lines are printed with `--verbose` and never stored.
"""

import argparse
import sys
import time
from datetime import UTC, datetime
from typing import Any

from eval.golden import (
    DEV,
    HOLDOUT2,
    READ_ONLY_SKIP,
    SPLIT_ALL,
    SPLITS,
    TUNING_SPLITS,
    Case,
    load_golden,
)
from eval.metrics import (
    ABSTAIN_LIKE,
    ANSWERABLE,
    FIXED_CHUNK_MODES,
    OVERLAP_THRESHOLD,
    CaseScore,
    aggregate,
)
from eval.oracle import ORACLE_MODE, run_oracle
from eval.probes import load_probes
from eval.report import (
    MODE_NAMES,
    cache_notes,
    footnotes,
    format_table,
    small_sample_notes,
    write_summary,
)
from eval.scoring import RECALL_K, add_generation, score_retrieval
from rag.cli_common import (
    add_floor_flag,
    add_gate_flag,
    add_rerank_flag,
    add_sufficiency_flag,
    open_or_report,
    settings_for,
)
from rag.constants import DEFAULT_K, EXPAND_MODES, REAL
from rag.floor import floor_for
from rag.gate import check
from rag.generation import CACHE_MODES
from rag.generation.answer import Answer, load_prompt
from rag.pipeline import AskError, AskResources, retrieve, run_ask
from rag.settings import RagSettings

SCOPE = REAL
CAUGHT = (RuntimeError, ValueError, OSError)  # AskError is a RuntimeError
TEST_WARNING = (
    "!!! TEST/HOLDOUT SPLIT IN THIS RUN: do not tune anything on it (test is contaminated; "
    "holdout is for the one-time final check). !!!"
)
HOLDOUT2_WARNING = (
    "!!! HOLDOUT2 SPLIT: unseen until now. Run it ONCE, with the prompt and settings you have "
    "already chosen, and change nothing afterwards. !!!"
)
DEV_REMINDER = "Running the dev split. Test is contaminated; holdout is for the final check."
MATCHING_LEVELS = {
    "document": "expected doc text is part of the chunk's doc_id or title (sections ignored)",
    "section": "document match plus the section text is part of the section path (hybrid only)",
    "text_overlap": (
        f"a top-{RECALL_K} hit shares >= {OVERLAP_THRESHOLD:.0%} of the words of the source "
        "chunk the case was drafted from (cases with source_text only)"
    ),
    "recall_k": RECALL_K,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.run", description=__doc__)
    parser.add_argument(
        "--mode",
        choices=[*MODE_NAMES, "both", ORACLE_MODE],
        default="both",
        help=f"basic, hybrid or both; {ORACLE_MODE}: oracle-routing experiment (needs "
        "--retrieval-only, dev or test)",
    )
    parser.add_argument("--split", choices=[*SPLITS, SPLIT_ALL], default=DEV)
    parser.add_argument("--limit", type=int, default=None, help="run only the first N cases")
    parser.add_argument(
        "--retrieval-only", action="store_true", help="no LLM: retrieval metrics only"
    )
    parser.add_argument("--prompt-version", default=None, help="default PROMPT_VERSION")
    parser.add_argument("--model", default=None, help="default LLM_MODEL_MAIN")
    parser.add_argument(
        "--expand", choices=EXPAND_MODES, default=None, help="hybrid step expansion (see rag.ask)"
    )
    parser.add_argument("--verbose", action="store_true", help="print one line per case")
    parser.add_argument(
        "--cache",
        choices=tuple(CACHE_MODES),
        default=None,
        help="LLM cache: readwrite (default LLM_CACHE_MODE), writeonly (live, still stores) or off",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="always call the model (same as --cache writeonly): honest latency",
    )
    add_gate_flag(parser)
    add_rerank_flag(parser)
    add_floor_flag(parser)
    add_sufficiency_flag(parser)
    parser.add_argument(
        "--probes",
        action="store_true",
        help="also run the unrelated-question probes (eval/probes_unrelated.jsonl) through "
        "retrieval and report how many the relevance floor blocks (no LLM, nothing tuned)",
    )
    return parser


_WARNED: set[str] = set()


def warn_once(warnings: list[str]) -> None:
    """Print each distinct retrieval warning (for example 'rerank unavailable') once per run."""
    for warning in warnings:
        if warning not in _WARNED:
            _WARNED.add(warning)
            print(f"warning: {warning}", file=sys.stderr)


def gate_override(args: argparse.Namespace) -> bool | None:
    """False for `--no-gate`; None lets `GATE_ENABLED` decide."""
    return False if args.no_gate else None


def evaluate_case(
    case: Case,
    mode: str,
    args: argparse.Namespace,
    settings: RagSettings,
    resources: AskResources,
) -> CaseScore:
    """One case in one mode. A failure becomes `error` on the score; it never stops the run."""
    started = time.perf_counter()
    answer: Answer | None = None
    gated: bool | None = None
    blocked: bool | None = None
    try:
        if args.retrieval_only:
            found = retrieve(
                case.question, resources, settings, mode=mode, scope=SCOPE, expand=args.expand
            )
            hits = found.hits
            warn_once(found.warnings)
            decision = check(found.signals, settings, mode=mode, enabled=gate_override(args))
            gated = decision.abstain if decision and not found.floor_blocked else None
            blocked = found.floor_blocked
        else:
            result = run_ask(
                case.question,
                mode=mode,
                scope=SCOPE,
                model=args.model,
                settings=settings,
                resources=resources,
                expand=args.expand,
                prompt_version=args.prompt_version,
                gate=gate_override(args),
            )
            hits, answer = result.hits, result.answer
            warn_once(result.warnings)
            active = check(result.signals, settings, mode=mode, enabled=gate_override(args))
            gated = result.gated if active and not result.floor_blocked else None
            blocked = result.floor_blocked
            if answer.failed:
                raise AskError(str(answer.error))
    except CAUGHT as exc:
        return CaseScore(case.id, case.expected_outcome, error=str(exc))
    sectioned = mode not in FIXED_CHUNK_MODES
    score = score_retrieval(case, hits, sectioned=sectioned)
    score.gated = gated
    score.floor_blocked = blocked if floor_for(settings, mode) is not None else None
    score.latency_s = time.perf_counter() - started
    if answer is not None:
        add_generation(score, case, hits, answer, sectioned=sectioned)
    return score


def _fraction(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def verbose_line(mode: str, score: CaseScore) -> str:
    if score.error:
        return f"{mode:<6} {score.case_id}  ERROR: {score.error}"
    parts = [
        f"{mode:<6} {score.case_id}",
        f"doc rank {score.doc_rank or '-'}",
        f"section rank {score.first_rank or '-'}",
        f"overlap@5 {_fraction(score.overlap5)}",
    ]
    if score.claims is not None:
        parts += [
            f"expected {score.expected}",
            f"claims {score.verified}/{score.claims} verified",
        ]
    if score.flags:
        parts.append(score.flags)
    if score.gated:
        parts.append("GATED")
    if score.floor_blocked:
        parts.append("FLOOR-BLOCKED")
    return "  ".join(parts)


def select_cases(cases: list[Case], split: str, limit: int | None) -> list[Case]:
    chosen = [
        case
        for case in cases
        if case.split == split or (split == SPLIT_ALL and case.split in TUNING_SPLITS)
    ]
    return chosen[:limit] if limit else chosen


def run_mode(
    mode: str,
    cases: list[Case],
    args: argparse.Namespace,
    settings: RagSettings,
    resources: AskResources,
) -> list[CaseScore]:
    scores = []
    for number, case in enumerate(cases, start=1):
        print(f"[{mode}] {number}/{len(cases)} {case.id}", file=sys.stderr)
        scores.append(evaluate_case(case, mode, args, settings, resources))
        if args.verbose:
            print(verbose_line(mode, scores[-1]))
    return scores


def probe_block_rate(
    mode: str, args: argparse.Namespace, settings: RagSettings, resources: AskResources
) -> tuple[float | None, int]:
    """(share of the unrelated probes the floor blocks, number of probes); retrieval only."""
    questions = [probe.question for probe in load_probes() if probe.group == "unrelated"]
    if floor_for(settings, mode) is None:
        return None, len(questions)
    blocked = 0
    for number, question in enumerate(questions, start=1):
        print(f"[{mode}] probe {number}/{len(questions)}", file=sys.stderr)
        found = retrieve(question, resources, settings, mode=mode, scope=SCOPE, expand=args.expand)
        blocked += found.floor_blocked
    return blocked / len(questions), len(questions)


def _settings_used(
    args: argparse.Namespace, settings: RagSettings, modes: list[str]
) -> dict[str, Any]:
    llm = not args.retrieval_only
    expand = args.expand or (settings.expand_mode if settings.expand_siblings else "off")
    return {
        "retrieval_only": args.retrieval_only,
        "model": (args.model or settings.llm_model_main) if llm else None,
        "prompt_version": (args.prompt_version or settings.prompt_version) if llm else None,
        "sufficiency_abstain": settings.sufficiency_abstain if llm else None,
        "expand_mode": expand,
        "cache_mode": settings.llm_cache_mode if llm else None,
        "gate": {
            "enabled": settings.gate_enabled and not args.no_gate,
            "dense_min": settings.gate_dense_min,
            "coverage_min": settings.gate_coverage_min,
        },
        "rerank": {
            "enabled": settings.rerank_enabled,
            "model": settings.rerank_model,
            "candidates": settings.rerank_candidates,
        },
        "floor": {
            "enabled": settings.retrieval_floor_enabled,
            "dense_hybrid": settings.retrieval_floor_dense_hybrid,
            "dense_basic": settings.retrieval_floor_dense_basic,
        },
        "k": {mode: DEFAULT_K[mode] for mode in modes},
        "recall_k": RECALL_K,
        "scope": SCOPE,
        "embedding_model": settings.embedding_model,
    }


def skipped_splits(split: str) -> tuple[str, ...]:
    """The splits this run must not even parse: everything the final evaluation reserves.

    Only `--split holdout2` loads the holdout2 rows (`all` means dev + test, see `select_cases`).
    """
    return () if split == HOLDOUT2 else READ_ONLY_SKIP


def _case_counts(
    golden: list[Case], cases: list[Case], skipped: tuple[str, ...] = ()
) -> dict[str, int | None]:
    """How many cases exist and how many can feed each kind of metric (counts only).

    A split that was not loaded (`skipped`) has no count (None): zero would be a false claim.
    """
    outcomes = [case.expected_outcome for case in cases]
    return {
        "golden": len(golden),
        **{
            split: None if split in skipped else sum(case.split == split for case in golden)
            for split in SPLITS
        },
        "run": len(cases),
        "with_expected_sections": sum(bool(case.expected_sections) for case in cases),
        "with_source_text": sum(bool(case.source_text) for case in cases),
        "expected_abstain": sum(outcome in ABSTAIN_LIKE for outcome in outcomes),
        "expected_answerable": sum(outcome in ANSWERABLE for outcome in outcomes),
        "with_traps": sum(bool(case.must_not_cite) for case in cases),
    }


def _error_notes(metrics: dict[str, dict[str, Any]], args: argparse.Namespace) -> list[str]:
    failed = {mode: values["errors"] for mode, values in metrics.items() if values["errors"]}
    if not failed:
        return []
    notes = [f"Errors (not counted in the averages): {failed}."]
    if not args.retrieval_only:
        notes.append(
            "If the LLM is unreachable, start it with `ollama serve`, or use --retrieval-only "
            "to measure retrieval without it."
        )
    return notes


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.mode == ORACLE_MODE:  # a separate experiment with its own table (see eval.oracle)
        return run_oracle(args)
    cache_mode = args.cache or ("writeonly" if args.no_cache else None)
    if args.no_cache and args.cache not in (None, "writeonly"):
        print("error: --no-cache conflicts with --cache " + args.cache, file=sys.stderr)
        return 2
    modes = list(MODE_NAMES) if args.mode == "both" else [args.mode]
    settings = settings_for(args)
    if cache_mode:
        settings = settings.model_copy(update={"llm_cache_mode": cache_mode})
    try:
        skipped = skipped_splits(args.split)
        golden = load_golden(skip_splits=skipped)
        if not args.retrieval_only:
            load_prompt(args.prompt_version or settings.prompt_version)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    cases = select_cases(golden, args.split, args.limit)
    if not cases:
        print(f"error: no cases in split {args.split!r}", file=sys.stderr)
        return 2
    counts = _case_counts(golden, cases, skipped)
    per_split = ", ".join(
        f"{split} {'not loaded' if counts[split] is None else counts[split]}" for split in SPLITS
    )
    print(
        f"Golden set: {counts['golden']} cases ({per_split}); running {len(cases)} ({args.split})."
    )
    print({DEV: DEV_REMINDER, HOLDOUT2: HOLDOUT2_WARNING}.get(args.split, TEST_WARNING))
    resources = open_or_report(settings)
    if resources is None:
        return 1
    try:
        scores = {mode: run_mode(mode, cases, args, settings, resources) for mode in modes}
        probe_rates = (
            {mode: probe_block_rate(mode, args, settings, resources) for mode in modes}
            if args.probes
            else {}
        )
    finally:
        resources.close()
    metrics = {mode: aggregate(found) for mode, found in scores.items()}
    for mode, (rate, count) in probe_rates.items():
        metrics[mode]["probe_block_rate"] = rate
        metrics[mode]["n"]["probe_block_rate"] = count
    print("\n" + format_table(metrics))
    notes = [
        *cache_notes(metrics),
        *footnotes(metrics),
        *small_sample_notes(metrics),
        *_error_notes(metrics, args),
    ]
    for note in notes:
        print(note)
    summary = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": args.split,
        "settings": _settings_used(args, settings, modes),
        "matching_levels": MATCHING_LEVELS,
        "cases": counts,
        "metrics": metrics,
    }
    print(f"\nSummary saved to {write_summary(summary)}")
    return 1 if all(values["errors"] == len(cases) for values in metrics.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
