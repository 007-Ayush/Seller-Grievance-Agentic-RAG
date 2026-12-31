"""The golden set: the case schema, loading and validation, and the dev/test/holdout splits.

`eval/golden.jsonl` (committed) holds the hand-reviewed seed cases; `eval/golden_local.jsonl`
(gitignored) holds reviewed cases drafted from the real documents; `eval/drafts.jsonl`
(gitignored) holds unreviewed drafts. One JSON object per line, same schema everywhere. Committed
cases contain generic wording and locators (document ids and section headings) only.
"""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).parent
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
LOCAL_PATH = EVAL_DIR / "golden_local.jsonl"
DRAFTS_PATH = EVAL_DIR / "drafts.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

ANSWER, PARTIAL, ABSTAIN, HUMAN = "answer", "partial", "abstain", "human"
OUTCOMES = (ANSWER, PARTIAL, ABSTAIN, HUMAN)
ISSUE_TYPES = (
    "suspension_termination",
    "appeal",
    "performance_standards",
    "prohibited_products",
    "fees",
    "returns_disputes",
    "other",
)
SOURCES = ("seed", "llm_draft")
DEV, TEST, HOLDOUT, HOLDOUT2 = "dev", "test", "holdout", "holdout2"
SPLITS = (DEV, TEST, HOLDOUT, HOLDOUT2)
# dev: tune on it. test: contaminated by earlier peeking, informational only. holdout: generated
# after the gate rule was frozen; read once for the final check, then relabelled (so its first-run
# numbers are not comparable to later runs). holdout2: generated after that, never evaluated until
# the one final run. `--split all` = dev + test only; the calibration tools refuse both holdouts.
TUNING_SPLITS = (DEV, TEST)
SPLIT_ALL = "all"  # a command-line choice only (never a case's split): every tuning split
MAX_TEXT_CHARS = 300  # a question or a note longer than this is probably pasted policy text

# Document-id keywords -> issue type, for labelling drafts (a reviewer can correct the file).
_ISSUE_KEYWORDS = (
    ("appeal", "appeal"),
    ("suspen", "suspension_termination"),
    ("suppress", "suspension_termination"),
    ("terminat", "suspension_termination"),
    ("performance", "performance_standards"),
    ("prohibited", "prohibited_products"),
    ("restricted", "prohibited_products"),
    ("fee", "fees"),
    ("return", "returns_disputes"),
    ("dispute", "returns_disputes"),
)


def split_for(case_id: str) -> str:
    """'dev' or 'test' from a tiny stable checksum of the id (the parity of its byte sum).

    Deterministic across runs and machines (Python's own `hash()` is randomised), so a case never
    moves between halves.
    """
    return DEV if sum(case_id.encode("utf-8")) % 2 == 0 else TEST


def guess_issue_type(doc_id: str) -> str:
    lowered = doc_id.lower()
    return next((kind for key, kind in _ISSUE_KEYWORDS if key in lowered), "other")


@dataclass(frozen=True)
class Locator:
    """Where an answer should come from: a document substring and, optionally, a section one.

    Titles and headings only, never policy text (see `eval.metrics` for how it is matched).
    """

    doc: str
    section: str | None = None


@dataclass
class Case:
    id: str
    question: str
    expected_outcome: str
    expected_issue_type: str
    expected_sections: list[Locator] = field(default_factory=list)
    must_not_cite: list[Locator] = field(default_factory=list)
    notes: str = ""
    source: str = "seed"
    split: str = DEV
    reviewed: bool = False
    source_chunk_id: str | None = None  # drafts only: lets the reviewer see the source chunk
    # llm_draft cases only: the chunk the question was drafted from (real text, so the file that
    # holds it is gitignored); used for the text-overlap retrieval metric
    source_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "question": self.question,
            "expected_outcome": self.expected_outcome,
            "expected_issue_type": self.expected_issue_type,
            "expected_sections": [_locator_dict(item) for item in self.expected_sections],
            "must_not_cite": [_locator_dict(item) for item in self.must_not_cite],
            "notes": self.notes,
            "source": self.source,
            "split": self.split,
            "reviewed": self.reviewed,
        }
        if self.source_chunk_id:
            data["source_chunk_id"] = self.source_chunk_id
        if self.source_text:
            data["source_text"] = self.source_text
        return data


def _locator_dict(locator: Locator) -> dict[str, str]:
    return {"doc": locator.doc, **({"section": locator.section} if locator.section else {})}


def _text(data: dict[str, Any], key: str, *, required: bool = True) -> str:
    value = data.get(key, "")
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"`{key}` must be a non-empty string" if required else f"bad `{key}`")
    if len(value) > MAX_TEXT_CHARS:
        raise ValueError(f"`{key}` is longer than {MAX_TEXT_CHARS} characters")
    return value.strip()


def _choice(data: dict[str, Any], key: str, allowed: Sequence[str]) -> str:
    value = data.get(key)
    if value not in allowed:
        raise ValueError(f"`{key}` must be one of {', '.join(allowed)}, got {value!r}")
    return value


def _locators(data: dict[str, Any], key: str) -> list[Locator]:
    items = data.get(key)
    if not isinstance(items, list):
        raise ValueError(f"`{key}` must be a list")
    found = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("doc"), str) or not item["doc"]:
            raise ValueError(f"`{key}` entries need a `doc` string")
        section = item.get("section")
        if section is not None and not isinstance(section, str):
            raise ValueError(f"`{key}` section must be a string")
        found.append(Locator(item["doc"], section or None))
    return found


def parse_case(data: dict[str, Any]) -> Case:
    """A validated `Case`; ValueError says what is wrong."""
    if not isinstance(data, dict):
        raise ValueError("a case must be a JSON object")
    if not isinstance(data.get("reviewed"), bool):
        raise ValueError("`reviewed` must be true or false")
    chunk_id = data.get("source_chunk_id")
    source_text = data.get("source_text")
    if source_text is not None and not isinstance(source_text, str):
        raise ValueError("`source_text` must be a string")
    source = _choice(data, "source", SOURCES)
    if source_text and source != "llm_draft":
        raise ValueError("`source_text` is only allowed on llm_draft cases (it is real text)")
    return Case(
        id=_text(data, "id"),
        question=_text(data, "question"),
        expected_outcome=_choice(data, "expected_outcome", OUTCOMES),
        expected_issue_type=_choice(data, "expected_issue_type", ISSUE_TYPES),
        expected_sections=_locators(data, "expected_sections"),
        must_not_cite=_locators(data, "must_not_cite"),
        notes=_text(data, "notes", required=False),
        source=source,
        split=_choice(data, "split", SPLITS),
        reviewed=data["reviewed"],
        source_chunk_id=chunk_id if isinstance(chunk_id, str) and chunk_id else None,
        source_text=source_text or None,
    )


def load_cases(*paths: Path) -> list[Case]:
    """Cases from the given JSONL files (missing files are skipped); ids must be unique."""
    cases: list[Case] = []
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                case = parse_case(json.loads(line))
                if case.id in seen:
                    raise ValueError(f"duplicate id {case.id!r}")
            except ValueError as exc:  # includes json.JSONDecodeError
                raise ValueError(f"{path.name}:{number}: {exc}") from exc
            seen.add(case.id)
            cases.append(case)
    return cases


def load_golden() -> list[Case]:
    """`golden.jsonl` plus `golden_local.jsonl` when it exists."""
    return load_cases(GOLDEN_PATH, LOCAL_PATH)


def write_cases(path: Path, cases: Sequence[Case], *, append: bool = False) -> None:
    """Write (or append) cases as JSONL; a rewrite goes through a temporary file."""
    lines = "".join(json.dumps(case.to_dict(), ensure_ascii=False) + "\n" for case in cases)
    if append:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(lines)
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(lines, encoding="utf-8")
    os.replace(temporary, path)
