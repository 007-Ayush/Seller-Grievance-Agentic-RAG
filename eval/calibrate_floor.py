"""`python -m eval.calibrate_floor`: choose the hard relevance floor of each mode from evidence.

Retrieval only, no LLM, floor and reranker off (so every question shows its raw similarity). For
both modes it measures the best dense cosine similarity of:
- every ANSWERABLE case (answer + partial) of the dev and test splits (holdout is never read);
- the unrelated probes (`eval/probes_unrelated.jsonl`, generic questions no document covers);
- the adjacent probes (close to the domain but not covered): reported only, never used to fit.

Rule (nothing is searched or optimised; the floor never blocks a known-answerable case):
- bound = lowest answerable value - 0.03;
- unrelated probes SEPARABLE (highest unrelated value < bound): floor = min(highest + 0.02, bound);
- otherwise floor = bound, and the report says loudly that the probes could not be told apart;
- both rounded DOWN to 2 decimals; the hybrid floor is also capped at GATE_DENSE_MIN (the floor
  is tier 1 and must not be stricter than the gate, the tier-2 weak-evidence abstention).

Then, for the recommended floor and the floor in the settings, it prints per mode how many
unrelated and adjacent probes the floor blocks, how many only the confidence gate would catch
(hybrid), which pass both (ids), and how many answerable cases are wrongly blocked (must be 0).
Test is contaminated: it only widens the answerable set the bound is derived from.
"""

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

from eval.golden import TUNING_SPLITS, load_golden
from eval.metrics import ANSWERABLE, percentile
from eval.probes import Probe, load_probes
from eval.run import SCOPE
from rag.gate import decide
from rag.pipeline import AskError, AskResources, open_resources, retrieve
from rag.settings import RagSettings, get_settings

MODES = ("basic", "hybrid")
BELOW_ANSWERABLE = 0.03  # the floor is at least this far below the lowest answerable value
ABOVE_UNRELATED = 0.02  # ... and, when possible, this far above the highest unrelated probe
GROUP_NAMES = ("answerable", "unrelated", "adjacent")


@dataclass(frozen=True)
class Reading:
    """One question's best dense similarity and, for hybrid, whether the gate would abstain."""

    id: str
    group: str  # 'answerable', 'unrelated' or 'adjacent'
    question: str
    dense: float
    gate_fires: bool = False


@dataclass(frozen=True)
class Recommendation:
    floor: float
    separable: bool
    capped: bool  # the hybrid floor was lowered to GATE_DENSE_MIN


def round_down(value: float) -> float:
    """Round down to 2 decimals (the product is rounded first: 0.57 * 100 is 56.99999999999999)."""
    return math.floor(round(value * 100, 4)) / 100


def recommend(
    unrelated: Sequence[float], answerable: Sequence[float], cap: float | None = None
) -> Recommendation:
    """The floor for one mode (see the module docstring); `cap` is the hybrid gate threshold."""
    bound = min(answerable) - BELOW_ANSWERABLE
    highest = max(unrelated)
    separable = highest < bound
    floor = round_down(min(highest + ABOVE_UNRELATED, bound) if separable else bound)
    capped = cap is not None and floor > cap
    return Recommendation(cap if capped and cap is not None else floor, separable, capped)


def blocked_by(readings: Sequence[Reading], floor: float) -> list[Reading]:
    return [r for r in readings if r.dense < floor]


def classify(readings: Sequence[Reading], floor: float) -> tuple[list[Reading], ...]:
    """(blocked by the floor, caught only by the gate, passing both) among `readings`."""
    blocked = blocked_by(readings, floor)
    rest = [r for r in readings if r.dense >= floor]
    return blocked, [r for r in rest if r.gate_fires], [r for r in rest if not r.gate_fires]


def measure(
    mode: str,
    probes: Sequence[Probe],
    answerable: Sequence[tuple[str, str]],
    settings: RagSettings,
    resources: AskResources,
) -> list[Reading]:
    """Retrieve every question once (floor off) and read its best dense similarity."""
    questions = [(case_id, "answerable", text) for case_id, text in answerable]
    questions += [(p.id, p.group, p.question) for p in probes]
    readings = []
    for number, (item_id, group, text) in enumerate(questions, start=1):
        print(f"[{mode}] {number}/{len(questions)} {item_id}", file=sys.stderr)
        got = retrieve(text, resources, settings, mode=mode, scope=SCOPE)
        if mode == "hybrid" and got.signals is not None:
            gate = decide(got.signals, settings).abstain
            readings.append(Reading(item_id, group, text, got.signals.dense_top1, gate))
        elif mode == "basic":
            readings.append(Reading(item_id, group, text, got.hits[0].score if got.hits else 0.0))
    return readings


def values(readings: Sequence[Reading], group: str) -> list[float]:
    return [r.dense for r in readings if r.group == group]


def print_distribution(mode: str, readings: Sequence[Reading]) -> None:
    print(f"\n{mode}: best dense similarity per group")
    print(f"  {'group':<11}{'n':>4}{'min':>8}{'p5':>8}{'median':>8}{'p95':>8}{'max':>8}")
    for name in GROUP_NAMES:
        found = values(readings, name)
        if found:
            p5, p95 = percentile(found, 0.05), percentile(found, 0.95)
            print(
                f"  {name:<11}{len(found):>4}{min(found):>8.3f}{p5:>8.3f}{median(found):>8.3f}"
                f"{p95:>8.3f}{max(found):>8.3f}"
            )


def _ids(readings: Sequence[Reading]) -> str:
    return ", ".join(r.id for r in readings) or "-"


def print_floor(mode: str, title: str, floor: float, readings: Sequence[Reading]) -> None:
    """What `floor` does to each group: blocked, gate-only (hybrid) and passing probes."""
    print(f"\n  {mode} floor {floor:.2f} ({title})")
    wrong = blocked_by([r for r in readings if r.group == "answerable"], floor)
    print(f"    answerable cases wrongly blocked: {len(wrong)} ({_ids(wrong)})  <- must be 0")
    for name in ("unrelated", "adjacent"):
        group = [r for r in readings if r.group == name]
        blocked, gate_only, passing = classify(group, floor)
        extra = f", gate only {len(gate_only)}" if mode == "hybrid" else ""
        print(
            f"    {name} probes (n={len(group)}): floor blocks {len(blocked)}{extra}, "
            f"pass both {len(passing)}"
        )
        if gate_only:
            print(f"      caught by the gate only: {_ids(gate_only)}")
        for reading in passing:
            print(f"      passes: {reading.id} dense {reading.dense:.3f} | {reading.question}")


def report(mode: str, readings: Sequence[Reading], settings: RagSettings) -> Recommendation | None:
    print_distribution(mode, readings)
    answerable, unrelated = values(readings, "answerable"), values(readings, "unrelated")
    if not answerable or not unrelated:
        print(f"  {mode}: nothing to calibrate (needs answerable cases and unrelated probes)")
        return None
    cap = settings.gate_dense_min if mode == "hybrid" else None
    chosen = recommend(unrelated, answerable, cap)
    bound = min(answerable) - BELOW_ANSWERABLE
    print(
        f"\n  lowest answerable {min(answerable):.4f}, highest unrelated {max(unrelated):.4f}, "
        f"bound (lowest answerable - {BELOW_ANSWERABLE}) {bound:.4f}"
    )
    if not chosen.separable:
        print(
            "  !!! the unrelated probes are NOT separable from the answerable cases by dense "
            "similarity alone: the floor stays at the bound (zero false blocks) and some "
            "probes pass."
        )
    if chosen.capped:
        print(f"  note: capped at GATE_DENSE_MIN {settings.gate_dense_min}")
    print_floor(mode, "recommended", chosen.floor, readings)
    current = (
        settings.retrieval_floor_dense_hybrid
        if mode == "hybrid"
        else settings.retrieval_floor_dense_basic
    )
    if current != chosen.floor:
        print_floor(mode, "current settings", current, readings)
    return chosen


def main() -> int:
    base = get_settings()
    settings = base.model_copy(update={"retrieval_floor_enabled": False, "rerank_enabled": False})
    probes = load_probes()
    answerable = [
        (c.id, c.question)
        for c in load_golden()
        if c.split in TUNING_SPLITS and c.expected_outcome in ANSWERABLE
    ]
    print(
        f"Floor calibration: {len(answerable)} answerable dev+test cases, "
        f"{sum(p.group == 'unrelated' for p in probes)} unrelated and "
        f"{sum(p.group == 'adjacent' for p in probes)} adjacent probes. Holdout is not read."
    )
    try:
        resources = open_resources(settings)
    except AskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        found = {
            mode: measure(mode, probes, answerable, settings, resources) for mode in MODES
        }
    finally:
        resources.close()
    chosen = {mode: report(mode, found[mode], base) for mode in MODES}
    print("\nSettings (environment variables):")
    names = {"hybrid": "RETRIEVAL_FLOOR_DENSE_HYBRID", "basic": "RETRIEVAL_FLOOR_DENSE_BASIC"}
    for mode, rec in chosen.items():
        if rec:
            print(f"  {names[mode]}={rec.floor:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
