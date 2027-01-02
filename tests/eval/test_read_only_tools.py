"""Read-only dev/test tools never parse holdout2; the label-review tool never rewrites it.

Spies and temp files only: nothing here touches the real golden files, the index or a model.
"""

import argparse
import ast
import json
from pathlib import Path

import pytest

import eval as eval_package
from eval import (
    calibrate_floor,
    calibrate_gate,
    oracle,
    review_labels,
    time_rerank,
)
from eval import run as eval_run
from eval.golden import HOLDOUT2, READ_ONLY_SKIP, parse_case
from eval.run import _case_counts, skipped_splits
from tests.eval.test_review_labels import PRIVATE, files, row, type_keys  # noqa: F401

BROKEN_FINAL = f'{{"id": "final-bad", "split": "holdout2", "question": "{PRIVATE}" oops\n'


class Stop(Exception):
    """Raised by a spy loader so a tool halts right after loading, before any real work."""


def spy_on(monkeypatch: pytest.MonkeyPatch, module, name: str = "load_golden") -> list[dict]:
    calls: list[dict] = []

    def fake(*args, **kwargs):
        calls.append(kwargs)
        raise Stop

    monkeypatch.setattr(module, name, fake)
    return calls


# --- the read-only tools pass the skip ---


def test_oracle_skips_holdout2(monkeypatch) -> None:
    calls = spy_on(monkeypatch, oracle)
    args = argparse.Namespace(
        retrieval_only=True, split="dev", probes=False, limit=None, expand=None
    )
    with pytest.raises(Stop):
        oracle.run_oracle(args)
    assert calls == [{"skip_splits": READ_ONLY_SKIP}]


def test_calibrate_gate_skips_holdout2(monkeypatch) -> None:
    calls = spy_on(monkeypatch, calibrate_gate)
    with pytest.raises(Stop):
        calibrate_gate.main(["--split", "dev"])
    assert calls == [{"skip_splits": READ_ONLY_SKIP}]


def test_calibrate_floor_skips_holdout2(monkeypatch) -> None:
    monkeypatch.setattr(calibrate_floor, "load_probes", lambda: [])
    calls = spy_on(monkeypatch, calibrate_floor)
    with pytest.raises(Stop):
        calibrate_floor.main()
    assert calls == [{"skip_splits": READ_ONLY_SKIP}]


def test_time_rerank_skips_holdout2(monkeypatch) -> None:
    calls = spy_on(monkeypatch, time_rerank)
    with pytest.raises(Stop):
        time_rerank.main(["--split", "dev"])
    assert calls == [{"skip_splits": READ_ONLY_SKIP}]


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("dev", READ_ONLY_SKIP),
        ("test", READ_ONLY_SKIP),
        ("holdout", READ_ONLY_SKIP),
        ("all", READ_ONLY_SKIP),
        (HOLDOUT2, ()),
    ],
)
def test_eval_run_skips_holdout2_unless_it_is_the_requested_split(
    monkeypatch, split, expected
) -> None:
    assert skipped_splits(split) == expected
    calls = spy_on(monkeypatch, eval_run)
    with pytest.raises(Stop):
        eval_run.main(["--retrieval-only", "--split", split])
    assert calls == [{"skip_splits": expected}]


def test_eval_run_does_not_claim_a_count_for_a_split_it_did_not_load() -> None:
    cases = [parse_case(row("d-1")), parse_case(row("t-1", "test"))]
    counts = _case_counts(cases, cases, READ_ONLY_SKIP)
    assert counts["holdout2"] is None and counts["dev"] == 1 and counts["golden"] == 2
    assert _case_counts(cases, cases)["holdout2"] == 0  # loaded and empty: a real zero


def test_review_labels_loads_with_the_skip(monkeypatch) -> None:
    seen: list[dict] = []
    monkeypatch.setattr(review_labels, "load_cases", lambda *paths, **kw: seen.append(kw) or [])
    assert review_labels.load_entries("dev") == []
    assert seen == [{"skip_splits": READ_ONLY_SKIP}] * 2  # once per golden file


# --- the review tool and holdout2 (using a deliberately broken holdout2 row) ---


def break_final_row(local: Path) -> None:
    local.write_bytes(local.read_bytes() + BROKEN_FINAL.encode())


def test_stats_prints_counts_only_even_with_a_broken_holdout2_row(files, capsys) -> None:  # noqa: F811
    _, local = files
    break_final_row(local)  # any parse of this row would raise
    assert review_labels.main(["--stats"]) == 0
    out = capsys.readouterr().out
    assert "holdout2: not shown" in out
    assert PRIVATE not in out and "final-bad" not in out and "final-1" not in out


def test_a_decision_leaves_every_other_line_byte_identical(files, monkeypatch) -> None:  # noqa: F811
    golden, local = files
    break_final_row(local)
    # a valid case in odd formatting: compact separators, trailing spaces, a Windows line ending
    odd = json.dumps(row("loc-odd", "holdout"), separators=(",", ":")).encode() + b"   \r\n"
    local.write_bytes(local.read_bytes() + odd)
    before = local.read_bytes().splitlines(keepends=True)
    entry = next(e for e in review_labels.load_entries("dev") if e.case.id == "loc-d2")
    type_keys(monkeypatch, "5")
    review_labels.review([entry])
    after = local.read_bytes().splitlines(keepends=True)
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert len(before) == len(after) and changed == [0]  # only the line of loc-d2
    # (read_rows would choke on the deliberately broken row, so parse the one line by hand)
    assert json.loads(after[0])["issue_type_reviewed"] is True
    assert BROKEN_FINAL.encode() in local.read_bytes() and odd in local.read_bytes()


def test_the_review_tool_has_no_whole_file_writer_left() -> None:
    source = Path(review_labels.__file__).read_text(encoding="utf-8")
    assert "write_cases" not in source and "replace_cases" in source


def test_review_labels_cannot_save_a_holdout2_case(files) -> None:  # noqa: F811
    _, local = files
    before = local.read_bytes()
    final = parse_case({**row("final-1", "holdout2"), "expected_issue_type": "fees"})
    with pytest.raises(ValueError, match="final-1"):
        review_labels.save(local, final)
    assert local.read_bytes() == before


# --- a guard for tools added later ---

# Tools that deliberately load every row (and why):
#   generate_cases.py: dedupes new drafts against ALL known questions, holdout2 included
#   review.py: accepts drafts into golden_local.jsonl and needs every id to avoid duplicates
#   backfill_source_text.py: rewrites whole files, so it must read every row
LOADS_EVERYTHING = {"generate_cases.py", "review.py", "backfill_source_text.py"}
LOADERS = {"load_cases", "load_golden"}


def _unfiltered_loader_calls(source: str) -> int:
    count = 0
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in LOADERS and not any(kw.arg == "skip_splits" for kw in node.keywords):
            count += 1
    return count


def test_a_new_eval_tool_must_pass_skip_splits_or_be_listed() -> None:
    folder = Path(eval_package.__file__).parent
    offenders = [
        path.name
        for path in sorted(folder.glob("*.py"))
        if path.name != "golden.py"  # the definitions themselves
        and _unfiltered_loader_calls(path.read_text(encoding="utf-8"))
        and path.name not in LOADS_EVERYTHING
    ]
    assert not offenders, (
        f"{offenders} load golden rows without skip_splits: pass skip_splits=READ_ONLY_SKIP "
        "(read-only dev/test tools never need holdout2) or add the file to LOADS_EVERYTHING "
        "with the reason"
    )


def test_the_allow_list_does_not_rot() -> None:
    folder = Path(eval_package.__file__).parent
    for name in LOADS_EVERYTHING:
        source = (folder / name).read_text(encoding="utf-8")
        assert _unfiltered_loader_calls(source), f"{name} no longer needs to be allow-listed"


def test_the_guard_itself_detects_an_unfiltered_call() -> None:
    assert _unfiltered_loader_calls("load_cases(path)") == 1
    assert _unfiltered_loader_calls("golden.load_golden()") == 1
    assert _unfiltered_loader_calls("load_golden(skip_splits=READ_ONLY_SKIP)") == 0
    assert _unfiltered_loader_calls("other(path)") == 0
