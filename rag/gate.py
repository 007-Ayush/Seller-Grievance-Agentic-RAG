"""The confidence gate: abstain, without calling the LLM, when the retrieval evidence is weak.

Hybrid (Version B) only; basic stays the ungated baseline. The rule is deliberately tiny and
conservative: abstain when the best dense cosine similarity (`GATE_DENSE_MIN`) or the
idf-weighted question-term coverage (`GATE_COVERAGE_MIN`) is below its threshold. The thresholds
sit just below the lowest value of any answerable golden case, so the gate fires only on clearly
unsupported questions and never silences a known-answerable one. Recalibrate with
`python -m eval.calibrate_gate` when documents are added. The reranker scores are recorded in
the signals but deliberately NOT used (no better than dense/coverage). A gate can still silence
an answerable question, so
watch `gate_false_abstain_rate` in the evaluation.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from rag.constants import HYBRID
from rag.messages import WEAK_EVIDENCE
from rag.retrieval.hit import Hit
from rag.retrieval.signals import RetrievalSignals
from rag.settings import RagSettings

NOT_COVERED_NOTE = (
    "The question does not appear to be covered by the available Walmart Marketplace policy "
    "documents."
)


@dataclass(frozen=True)
class GateDecision:
    abstain: bool
    reason: str  # e.g. 'weak evidence: dense 0.41 < 0.52'; empty when not abstaining
    signals: RetrievalSignals | None


def describe_signals(signals: RetrievalSignals) -> str:
    """One line with the signal values (CLI and UI)."""
    text = (
        f"dense top1 {signals.dense_top1:.2f} | dense top3 mean {signals.dense_top3_mean:.2f} | "
        f"bm25 {signals.bm25_top1_norm:.2f} | coverage {signals.idf_coverage:.2f}"
    )
    if signals.rerank_top1 is not None:
        text += f" | rerank top1 {signals.rerank_top1:.2f}"
    return text


def closest_titles(hits: Sequence[Hit], limit: int = 3) -> list[str]:
    """Distinct document titles of the best hits, best first (shown for an abstained question)."""
    return list(dict.fromkeys(hit.chunk.doc_title for hit in hits))[:limit]


def decide(signals: RetrievalSignals | None, settings: RagSettings) -> GateDecision:
    """Apply the thresholds (a value equal to its threshold passes). No signals: no abstaining."""
    if signals is None:
        return GateDecision(False, "", None)
    reasons = []
    if signals.dense_top1 < settings.gate_dense_min:
        reasons.append(f"dense {signals.dense_top1:.2f} < {settings.gate_dense_min:.2f}")
    if signals.idf_coverage < settings.gate_coverage_min:
        reasons.append(f"coverage {signals.idf_coverage:.2f} < {settings.gate_coverage_min:.2f}")
    reason = f"{WEAK_EVIDENCE}: " + ", ".join(reasons) if reasons else ""
    return GateDecision(bool(reasons), reason, signals)


def check(
    signals: RetrievalSignals | None,
    settings: RagSettings,
    *,
    mode: str,
    enabled: bool | None = None,
) -> GateDecision | None:
    """The decision for one retrieval, or None when the gate does not apply (basic mode, or off).

    `enabled` (a per-call override such as `--no-gate`) wins over `settings.gate_enabled`.
    """
    active = settings.gate_enabled if enabled is None else enabled
    if mode != HYBRID or not active:
        return None
    return decide(signals, settings)
