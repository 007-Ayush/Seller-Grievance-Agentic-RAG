"""Printing and saving evaluation results: a grouped comparison table and a summary file."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from eval.golden import RESULTS_DIR
from eval.metrics import FIXED_CHUNK_MODES
from rag.constants import BASIC, HYBRID

MODE_NAMES = {BASIC: "A basic", HYBRID: "B hybrid"}  # one entry per `rag.constants.MODES`
SMALL_SAMPLE = 10  # a rate computed from fewer cases than this is an anecdote
MISSING = "-"
NOT_AVAILABLE = "n/a"


class Row(NamedTuple):
    key: str  # key in `aggregate`
    label: str
    # pct: a share shown as % (difference in points); num: a plain number (difference as is);
    # rel: a cost (difference in %); int: a count
    kind: str
    section: bool = False  # section-level metric: not defined for fixed chunks (shown as n/a)
    live: bool = False  # latency: only live (uncached) calls count; n/a when all were cached


GROUPS: tuple[tuple[str, tuple[Row, ...]], ...] = (
    (
        "Run",
        (Row("cases", "Cases run", "int"), Row("errors", "Cases with errors", "int")),
    ),
    (
        "Retrieval: document level (right document, both modes)",
        (
            Row("doc_recall_at_5", "Doc recall@5", "pct"),
            Row("doc_mrr", "Doc MRR (top 5)", "num"),
            Row("doc_recall_at_context", "Doc recall@context (incl. expanded)", "pct"),
        ),
    ),
    (
        "Retrieval: section level (right section, hybrid only)",
        (
            Row("section_recall_at_5", "Section recall@5", "pct", True),
            Row("section_mrr", "Section MRR (top 5)", "num", True),
            Row("section_recall_at_context", "Section recall@context", "pct", True),
        ),
    ),
    (
        "Retrieval: text overlap with the source chunk (drafted cases)",
        (Row("overlap_recall_at_5", "Overlap recall@5", "pct"),),
    ),
    (
        "Generation",
        (
            Row("doc_citation_precision", "Doc citation precision", "pct"),
            Row("doc_citation_recall", "Doc citation recall", "pct"),
            Row("section_citation_precision", "Section citation precision", "pct", True),
            Row("section_citation_recall", "Section citation recall", "pct", True),
            Row("quote_verified_rate", "Quote verified rate", "pct"),
            Row("trap_rate", "Trap rate (lower is better)", "pct"),
            Row("claims_per_answer", "Claims per answer", "num"),
            Row("citations_corrected", "Citations corrected (total)", "int"),
        ),
    ),
    (
        "Answerability (the system answers when it gives at least one claim)",
        (
            Row("abstain_recall", "Abstain recall", "pct"),
            Row("abstain_precision", "Abstain precision", "pct"),
            Row("answerable_recall", "Answerable recall", "pct"),
            Row("answerable_precision", "Answerable precision", "pct"),
            Row("false_answer_rate", "False-answer rate (lower is better)", "pct"),
            Row("partial_flag_rate", "Partial-flag rate (answers with gaps listed)", "pct"),
            Row("outcome_accuracy", "Outcome accuracy, 3-class (secondary)", "pct"),
        ),
    ),
    (
        "Relevance floor (blocks unrelated questions: no sources, no LLM; both modes)",
        (
            Row("floor_blocked_rate", "Blocked by the floor (share of cases)", "pct"),
            Row("floor_abstain_recall", "Floor block rate (expected abstain)", "pct"),
            Row(
                "floor_false_block_rate",
                "Floor false-block rate (answerable, must be 0)",
                "pct",
            ),
            Row("probe_block_rate", "Unrelated probes blocked (--probes)", "pct"),
        ),
    ),
    (
        "Confidence gate (hybrid only; abstains without calling the LLM)",
        (
            Row("gated_rate", "Gated (share of cases)", "pct"),
            Row("gate_abstain_recall", "Gate abstain recall (expected abstain)", "pct"),
            Row(
                "gate_false_abstain_rate",
                "Gate false-abstain rate (answerable, lower is better)",
                "pct",
            ),
        ),
    ),
    (
        "Sufficiency (the model's own verdict; prompts answer_v7 and later, '-' otherwise)",
        (
            Row("sufficiency_no_recall", "Verdict 'no' (expected abstain)", "pct"),
            Row(
                "sufficiency_false_no_rate",
                "Verdict 'no' (answerable, must be low)",
                "pct",
            ),
            Row("sufficiency_partly_rate", "Verdict 'partly' (share of verdicts)", "pct"),
            Row("suppressed_claims_total", "Claims dropped after a 'no' (total)", "int"),
        ),
    ),
    (
        "Operational",
        (
            Row("latency_mean", "Latency mean (s), live calls", "rel", live=True),
            Row("latency_median", "Latency median (s), live calls", "rel", live=True),
            Row("latency_p90", "Latency p90 (s), live calls", "rel", live=True),
            Row("latency_n", "Live (uncached) calls", "int"),
            Row("cached_answers", "Answers served from cache", "int"),
            Row("prompt_tokens_mean", "Prompt tokens (mean)", "rel"),
            Row("completion_tokens_mean", "Completion tokens (mean)", "rel"),
            Row("cache_hit_rate", "Cache hit rate", "pct"),
        ),
    ),
)
ROWS = tuple(row for _, rows in GROUPS for row in rows)


def _value(value: float | None, kind: str) -> str:
    if value is None:
        return MISSING
    if kind == "pct":
        return f"{value * 100:.1f}%"
    if kind == "int":
        return str(int(value))
    return f"{value:.1f}" if kind == "rel" else f"{value:.3f}"


def _difference(a: float | None, b: float | None, kind: str) -> str:
    if a is None or b is None:
        return MISSING
    if kind == "pct":
        return f"{(b - a) * 100:+.1f} pp"
    if kind == "rel":
        return f"{(b - a) / a * 100:+.0f}%" if a else MISSING
    return f"{b - a:+.3f}" if kind == "num" else f"{int(b - a):+d}"


def _cell(row: Row, mode: str, values: dict[str, Any]) -> str:
    """A table cell: the value, with its case count (n=...) for averaged metrics."""
    value = values.get(row.key)
    if value is None and row.section and mode in FIXED_CHUNK_MODES:
        return NOT_AVAILABLE
    if value is None and row.live and values.get("cached_answers"):
        return "n/a (all cached)"
    text = _value(value, row.kind)
    count = values.get("n", {}).get(row.key)
    return f"{text} (n={count})" if value is not None and count is not None else text


def _line(row: list[str], widths: list[int]) -> str:
    cells = [
        cell.ljust(widths[0]) if column == 0 else cell.rjust(widths[column])
        for column, cell in enumerate(row)
    ]
    return "  ".join(cells).rstrip()


def format_table(metrics: dict[str, dict[str, Any]]) -> str:
    """Metrics grouped in sections; columns are the modes that ran, plus 'B vs A' for both."""
    modes = [mode for mode in MODE_NAMES if mode in metrics]
    both = len(modes) == len(MODE_NAMES)
    header = ["Metric", *(MODE_NAMES[mode] for mode in modes), *(["B vs A"] if both else [])]
    table = [header]
    for title, rows in GROUPS:
        table.append([title, *[""] * (len(header) - 1)])
        for row in rows:
            cells = [_cell(row, mode, metrics[mode]) for mode in modes]
            line = [f"  {row.label}", *cells]
            if both:
                first, second = (metrics[mode].get(row.key) for mode in modes)
                line.append(_difference(first, second, row.kind))
            table.append(line)
    widths = [max(len(line[column]) for line in table) for column in range(len(header))]
    lines = [_line(line, widths) for line in table]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def cache_notes(metrics: dict[str, dict[str, Any]]) -> list[str]:
    """Always printed under the table: how many answers were replayed from the LLM cache."""
    labelled = len(metrics) > 1
    notes = []
    for mode, values in metrics.items():
        label = f" ({MODE_NAMES.get(mode, mode)})" if labelled else ""
        total = values.get("answers", 0)
        if total:
            notes.append(
                f"LLM cache{label}: {values.get('cached_answers', 0)} of {total} answers "
                "served from cache."
            )
        else:
            notes.append(f"LLM cache{label}: no LLM answers in this run.")
    if any(values.get("cached_answers") for values in metrics.values()):
        notes.append(
            "Quality metrics are valid (temperature 0 replays); latency numbers are computed "
            "only over live (uncached) calls."
        )
    return notes


def footnotes(metrics: dict[str, dict[str, Any]]) -> list[str]:
    """Explanations for the table that apply to what was actually shown."""
    notes = ["(n=...) is the number of cases a rate is based on."]
    fixed = [mode for mode in metrics if mode in FIXED_CHUNK_MODES]
    if fixed:
        notes.append(
            "n/a: fixed chunks (A basic) have no section path, so section-level matching is "
            "not defined for them. Compare A and B on the document-level and overlap rows."
        )
    if any(values.get("overlap_recall_at_5") is not None for values in metrics.values()):
        notes.append(
            "Overlap recall@5: a top-5 hit shares at least half of the words of the chunk the "
            "case was drafted from. Only cases with source_text take part."
        )
    if any(values.get("outcome_accuracy") is not None for values in metrics.values()):
        notes.append(
            "Outcome accuracy (3-class answer / partial / abstain) is secondary: the model "
            "nearly always lists a gap, so 'partial' dominates. Read the answerability rows."
        )
    if any(values.get("sufficiency_partly_rate") is not None for values in metrics.values()):
        notes.append(
            "Sufficiency: a verdict 'no' is an abstention (no claims), so it also counts in the "
            "answerability rows; the model still ran, so those cases stay in latency and tokens."
        )
    if any(values.get("floor_blocked_rate") is not None for values in metrics.values()):
        notes.append(
            "Floor: blocked cases retrieve nothing and give no claims, so they count as "
            "abstentions (and as retrieval misses when the case was answerable); they skip the "
            "gate, so the gate rows count the other cases only, and they are left out of "
            "latency, token and cache statistics."
        )
    if any(values.get("gated_rate") is not None for values in metrics.values()):
        notes.append(
            "Gate: gated cases give no claims, so they count as abstentions in the answerability "
            "rows; they are left out of latency, token and cache statistics (no LLM call)."
        )
    return notes


def small_sample_notes(metrics: dict[str, dict[str, Any]]) -> list[str]:
    """One line per mode listing the metrics computed from fewer than SMALL_SAMPLE cases."""
    notes = []
    for mode, values in metrics.items():
        counts = values.get("n", {})
        small = [
            f"{row.label} (n={counts[row.key]})"
            for row in ROWS
            if 0 < counts.get(row.key, 0) < SMALL_SAMPLE
        ]
        if small:
            notes.append(
                f"WARNING small sample, {MODE_NAMES.get(mode, mode)}: fewer than {SMALL_SAMPLE} "
                f"cases behind {', '.join(small)}. Treat these as anecdotes."
            )
    return notes


def write_summary(summary: dict[str, Any], directory: Path = RESULTS_DIR) -> Path:
    """Save one aggregate summary (metrics, counts and settings only: no per-case data)."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"summary_{stamp}.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path
