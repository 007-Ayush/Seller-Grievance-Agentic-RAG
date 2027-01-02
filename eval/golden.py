"""The golden set: the case schema, loading and validation, and the dev/test/holdout splits.

`eval/golden.jsonl` (committed) holds the hand-reviewed seed cases; `eval/golden_local.jsonl`
(gitignored) holds reviewed cases drafted from the real documents; `eval/drafts.jsonl`
(gitignored) holds unreviewed drafts. One JSON object per line, same schema everywhere. Committed
cases contain generic wording and locators (document ids and section headings) only.
"""

import json
import os
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.agents.constants import ISSUE_TYPES  # the one definition of the classes

EVAL_DIR = Path(__file__).parent
GOLDEN_PATH = EVAL_DIR / "golden.jsonl"
LOCAL_PATH = EVAL_DIR / "golden_local.jsonl"
DRAFTS_PATH = EVAL_DIR / "drafts.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

ANSWER, PARTIAL, ABSTAIN, HUMAN = "answer", "partial", "abstain", "human"
OUTCOMES = (ANSWER, PARTIAL, ABSTAIN, HUMAN)
SOURCES = ("seed", "llm_draft")
# Who vouches for a reviewed `expected_issue_type` (the `issue_type_source` field):
# a person; the deterministic rule "abstain/human cases are class `other`"; or the model's
# proposal agreeing with the document-name guess (`eval.review_labels --auto`).
HUMAN_LABEL, AUTO_RULE_LABEL, AUTO_AGREED_LABEL = "human", "auto-rule", "auto-agreed"
LABEL_SOURCES = (HUMAN_LABEL, AUTO_RULE_LABEL, AUTO_AGREED_LABEL)
UNREVIEWED = "unreviewed"
DEV, TEST, HOLDOUT, HOLDOUT2 = "dev", "test", "holdout", "holdout2"
SPLITS = (DEV, TEST, HOLDOUT, HOLDOUT2)
# dev: tune on it. test: contaminated by earlier peeking, informational only. holdout: generated
# after the gate rule was frozen; read once for the final check, then relabelled (so its first-run
# numbers are not comparable to later runs). holdout2: generated after that, never evaluated until
# the one final run. `--split all` = dev + test only; the calibration tools refuse both holdouts.
TUNING_SPLITS = (DEV, TEST)
# What every read-only dev/test tool passes as `skip_splits`: the one-shot final split is never
# parsed, held in memory or rewritten by a tool that has no business with it.
READ_ONLY_SKIP = (HOLDOUT2,)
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
    # Appended last so no earlier guess changes: these documents used to fall through to `other`.
    ("selling-privileges", "selling_requirements"),
    ("marketplace-terms-of-use", "selling_requirements"),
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
    # True once a person confirmed or fixed `expected_issue_type` (`eval.review_labels`). Written
    # to the file only when True, so files that were never reviewed keep their exact bytes.
    issue_type_reviewed: bool = False
    # Who vouches for the label (one of LABEL_SOURCES), only ever set together with
    # `issue_type_reviewed`. Missing on a reviewed case means a person (older review files).
    issue_type_source: str | None = None

    @property
    def label_source(self) -> str | None:
        """Who vouches for the label, or None while it is only the document-name guess."""
        if not self.issue_type_reviewed:
            return None
        return self.issue_type_source or HUMAN_LABEL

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
        if self.issue_type_reviewed:
            data["issue_type_reviewed"] = True
        if self.issue_type_source:
            data["issue_type_source"] = self.issue_type_source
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
    label_reviewed = data.get("issue_type_reviewed", False)
    if not isinstance(label_reviewed, bool):
        raise ValueError("`issue_type_reviewed` must be true or false")
    label_source = data.get("issue_type_source")
    if label_source is not None:
        if label_source not in LABEL_SOURCES:
            raise ValueError(f"`issue_type_source` must be one of {', '.join(LABEL_SOURCES)}")
        if not label_reviewed:
            raise ValueError("`issue_type_source` needs `issue_type_reviewed` to be true")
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
        issue_type_reviewed=label_reviewed,
        issue_type_source=label_source,
    )


def _split_marker(skip_splits: Collection[str], *, binary: bool = False) -> re.Pattern[Any] | None:
    """A regex that recognises, on a RAW line, a top-level `"split": "<name>"` of a skipped split.

    It tolerates any whitespace around the colon, so hand-edited or differently formatted files
    still match. Inside a JSON string a quote is escaped (`\\"`), so a question or note that
    merely CONTAINS the text `"split": "holdout2"` does not match: the closing quote after
    `split` would be preceded by a backslash. Matching is purely textual (no JSON parsing),
    which is the point: the line is dropped before anything parses or validates it.
    """
    unknown = sorted(set(skip_splits) - set(SPLITS))
    if unknown:
        raise ValueError(f"unknown split(s) in skip_splits: {', '.join(unknown)}")
    if not skip_splits:
        return None
    names = "|".join(re.escape(name) for name in sorted(skip_splits))
    pattern = rf'"split"\s*:\s*"(?:{names})"'
    return re.compile(pattern.encode() if binary else pattern)


def load_cases(*paths: Path, skip_splits: Collection[str] = ()) -> list[Case]:
    """Cases from the given JSONL files (missing files are skipped); ids must be unique.

    `skip_splits` drops the lines of those splits BEFORE `json.loads` and `parse_case` (a regex
    on the raw line, see `_split_marker`): the rows are not validated, not turned into `Case`
    objects and cannot show up in an error message. Read-only dev/test tools pass
    `READ_ONLY_SKIP` so the final `holdout2` rows are never parsed by them.

    The default (nothing skipped) is exactly the old behaviour, and it must stay the default:
    `review.py` and `generate_cases.py` need every id, `backfill_source_text.py` rewrites whole
    files, and the final holdout2 evaluation needs the rows themselves. Two honest trade-offs:

    * a skipped row is not validated, and the duplicate-id check cannot see skipped ids, so a
      dev case that repeats a holdout2 id is NOT caught by a skipping load (a default load
      still catches it);
    * the filter is textual: a row whose `split` key is written in an exotic way (for example
      with unicode escapes in the key name) would not be recognised and is parsed as before.
      `json.dumps`, which writes every file here, never produces that.
    """
    marker = _split_marker(skip_splits)
    cases: list[Case] = []
    seen: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip() or (marker and marker.search(line)):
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


def label_source_counts(cases: Sequence[Case]) -> dict[str, int]:
    """How many labels each source vouches for, plus the ones nobody has vouched for yet."""
    counts = dict.fromkeys((*LABEL_SOURCES, UNREVIEWED), 0)
    for case in cases:
        counts[case.label_source or UNREVIEWED] += 1
    return counts


def load_golden(skip_splits: Collection[str] = ()) -> list[Case]:
    """`golden.jsonl` plus `golden_local.jsonl` when it exists (see `load_cases` for the skip)."""
    return load_cases(GOLDEN_PATH, LOCAL_PATH, skip_splits=skip_splits)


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


def replace_cases(
    path: Path, changes: Mapping[str, Case], *, skip_splits: Collection[str] = READ_ONLY_SKIP
) -> None:
    """Replace the lines of the cases in `changes` (id -> new case); copy every other byte as is.

    Why not `write_cases(path, load_cases(path) with one case swapped)`: that re-serialises EVERY
    case, so one decision would normalise the whole file (key order, spacing, dropped unknown
    keys, trimmed text) and would have to parse rows the tool must never touch (holdout2). Here
    the file is handled as raw bytes: a line is parsed only to read its `id`, and only the lines
    named in `changes` are rewritten (with their own line ending). Lines of `skip_splits`
    (by default the final holdout2) are neither parsed nor replaceable, and so are blank lines,
    other splits and anything unparseable: they are copied byte for byte, in order.

    A case that is not found (an unknown id, or a skipped split) raises ValueError before
    anything is written. The new content goes to `<file>.tmp` in the same directory and is
    swapped in with `os.replace`, so a failed write leaves the old file intact.
    """
    marker = _split_marker(skip_splits, binary=True)
    pending = dict(changes)
    output: list[bytes] = []
    for line in path.read_bytes().splitlines(keepends=True):
        body = line.rstrip(b"\r\n")
        case_id = None if not body.strip() or (marker and marker.search(line)) else _line_id(body)
        if case_id in pending:
            ending = line[len(body) :]
            new = json.dumps(pending.pop(case_id).to_dict(), ensure_ascii=False)
            output.append(new.encode("utf-8") + ending)
        else:
            output.append(line)
    if pending:
        raise ValueError(f"not found in {path.name} (or in a skipped split): {sorted(pending)}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_bytes(b"".join(output))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _line_id(body: bytes) -> str | None:
    """The `id` of a JSONL line, or None when the line is not a JSON object with a string id."""
    try:
        data = json.loads(body)
    except ValueError:
        return None
    return data.get("id") if isinstance(data, dict) and isinstance(data.get("id"), str) else None
