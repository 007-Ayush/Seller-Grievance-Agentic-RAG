"""The unrelated-question probes: generic, hand-written questions that no policy document covers.

`eval/probes_unrelated.jsonl` (committed, no corpus text) has two groups:
- `unrelated`: nothing to do with selling on a marketplace (cooking, sport, code...). The relevance
  floor must block these; their highest dense similarity bounds the floor from below.
- `adjacent`: close to the domain (other marketplaces, Walmart as a shopper) but not covered by
  the seller policy documents. Reported only: they are never used to set the floor.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from eval.golden import EVAL_DIR

PROBES_PATH = EVAL_DIR / "probes_unrelated.jsonl"
GROUPS = ("unrelated", "adjacent")


@dataclass(frozen=True)
class Probe:
    id: str
    question: str
    group: str


def load_probes(path: Path = PROBES_PATH) -> list[Probe]:
    """The probes in file order; a malformed line is a ValueError naming the line."""
    probes = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            probe = Probe(str(data["id"]), str(data["question"]), str(data["group"]))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{path.name} line {number}: bad probe ({exc})") from exc
        if probe.group not in GROUPS:
            raise ValueError(f"{path.name} line {number}: group must be one of {GROUPS}")
        probes.append(probe)
    return probes
