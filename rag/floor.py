"""The hard relevance floor: a question far from every policy topic retrieves nothing at all.

Tier 1 of two (basic and hybrid): when the best raw dense cosine similarity of the query is below
the floor of the mode, the search returns no chunks, the UI and CLI show no sources, and the LLM
is not called. Tier 2 is the confidence gate (`rag.gate`, hybrid only), which abstains on weak
evidence but still lists the closest documents. The floor comes first; the two states never
overlap. The floor values are calibrated by `python -m eval.calibrate_floor` and sit below the
lowest answerable golden case, so the floor only catches questions that are not about
Walmart Marketplace seller policy at all. Questions near a policy topic still need the gate or a
sufficiency check.
"""

from rag.constants import MODES
from rag.settings import RagSettings

FLOOR_NOTE = (
    "This question looks unrelated to Walmart Marketplace seller policy, so no sources were "
    "retrieved."
)
FLOOR_HINT = (
    "Rephrase it around a policy, program or what happened to your account or orders, or contact "
    "Seller Support."
)
FLOOR_TITLE = "No relevant sources (unrelated question)"


class BelowFloor(Exception):  # noqa: N818  (a control-flow signal, not an error)
    """The best dense similarity is below the floor: raised by the search, caught by `retrieve`."""

    def __init__(self, dense_top1: float, floor: float) -> None:
        super().__init__(floor_reason(dense_top1, floor))
        self.dense_top1 = dense_top1
        self.floor = floor


def floor_reason(dense_top1: float, floor: float) -> str:
    """e.g. 'unrelated: dense 0.41 < 0.55'."""
    return f"unrelated: dense {dense_top1:.2f} < {floor:.2f}"


def floor_setting(mode: str) -> str:
    """The settings field holding the floor of `mode` (its environment variable is upper-cased)."""
    return f"retrieval_floor_dense_{mode}"


def floor_for(settings: RagSettings, mode: str) -> float | None:
    """The floor that applies to `mode`, or None (floor off, or a mode without one)."""
    if not settings.retrieval_floor_enabled or mode not in MODES:
        return None
    return getattr(settings, floor_setting(mode))
