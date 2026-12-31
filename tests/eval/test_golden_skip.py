"""Loader skip and the line-level writer in `eval.golden` (synthetic rows only, temp files).

The point of both: a dev/test tool must never parse a holdout2 row, and the label-review tool must
never change one. Every holdout2-looking row below is made up, and some are deliberately broken
so that any attempt to parse them would show up as an error.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from eval import golden
from eval.golden import (
    HOLDOUT2,
    READ_ONLY_SKIP,
    Case,
    load_cases,
    load_golden,
    parse_case,
    replace_cases,
)
from tests.eval.test_review_labels import PRIVATE, row

BROKEN_FINAL = (
    f'{{"id": "final-bad", "split": "holdout2", "question": "{PRIVATE}" this is not json\n'
)


def dumps(data: dict) -> bytes:
    return json.dumps(data).encode("utf-8")


def reviewed(case_id: str, label: str = "fees") -> Case:
    """The case `row(case_id)` after a human decision (what the review tool would save)."""
    return replace(
        parse_case(row(case_id)),
        expected_issue_type=label,
        issue_type_reviewed=True,
        issue_type_source="human",
    )


# --- load_cases(skip_splits=...) ---


def test_skipped_rows_are_not_parsed_even_when_malformed(tmp_path: Path) -> None:
    path = tmp_path / "local.jsonl"
    path.write_bytes(dumps(row("d-1")) + b"\n" + BROKEN_FINAL.encode() + dumps(row("d-2")) + b"\n")
    cases = load_cases(path, skip_splits=READ_ONLY_SKIP)
    assert [case.id for case in cases] == ["d-1", "d-2"]  # no parse error, no Case for the row
    with pytest.raises(ValueError, match=r"local\.jsonl:2"):  # a default load still sees it
        load_cases(path)


def test_the_default_load_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "local.jsonl"
    path.write_bytes(dumps(row("d-1")) + b"\n" + dumps(row("final-1", "holdout2")) + b"\n")
    assert [c.id for c in load_cases(path)] == ["d-1", "final-1"]
    assert [c.id for c in load_cases(path, skip_splits=())] == ["d-1", "final-1"]
    assert [c.id for c in load_cases(path, skip_splits=[HOLDOUT2])] == ["d-1"]  # any collection


@pytest.mark.parametrize(
    "split_key",
    [
        '"split": "holdout2"',
        '"split":"holdout2"',
        '"split" : "holdout2"',
        '"split"\t:\t"holdout2"',
        '"split"  :  "holdout2"',
    ],
)
def test_whitespace_variants_of_the_split_key_are_recognised(tmp_path: Path, split_key) -> None:
    path = tmp_path / "local.jsonl"
    path.write_text(f'{{{split_key}, "id": "x", "question": "{PRIVATE} broken\n', encoding="utf-8")
    assert load_cases(path, skip_splits=READ_ONLY_SKIP) == []
    with pytest.raises(ValueError):  # without the skip the same line is parsed (and fails)
        load_cases(path)


def test_other_splits_and_look_alikes_are_not_skipped(tmp_path: Path) -> None:
    tricky = {**row("tricky"), "question": 'say "split": "holdout2" aloud?'}  # quotes get escaped
    path = tmp_path / "local.jsonl"
    path.write_bytes(
        b"".join(
            dumps(data) + b"\n"
            for data in (row("t-1", "test"), row("h-1", "holdout"), tricky, row("d-1"))
        )
    )
    ids = [c.id for c in load_cases(path, skip_splits=READ_ONLY_SKIP)]
    assert ids == ["t-1", "h-1", "tricky", "d-1"]


def test_a_skipping_load_cannot_see_duplicate_ids_of_skipped_rows(tmp_path: Path) -> None:
    """The documented trade-off: the cross-split duplicate check needs a full load."""
    path = tmp_path / "local.jsonl"
    path.write_bytes(dumps(row("same")) + b"\n" + dumps(row("same", "holdout2")) + b"\n")
    assert [c.id for c in load_cases(path, skip_splits=READ_ONLY_SKIP)] == ["same"]
    with pytest.raises(ValueError, match="duplicate id"):
        load_cases(path)


def test_an_unknown_split_name_is_an_error_not_a_silent_no_op(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="holdout3"):
        load_cases(tmp_path / "missing.jsonl", skip_splits=("holdout3",))


def test_load_golden_passes_the_skip_through(tmp_path: Path, monkeypatch) -> None:
    seed, local = tmp_path / "golden.jsonl", tmp_path / "golden_local.jsonl"
    seed.write_bytes(dumps(row("s-1")) + b"\n")
    local.write_bytes(BROKEN_FINAL.encode() + dumps(row("l-1")) + b"\n")
    monkeypatch.setattr(golden, "GOLDEN_PATH", seed)
    monkeypatch.setattr(golden, "LOCAL_PATH", local)
    assert [c.id for c in load_golden(skip_splits=READ_ONLY_SKIP)] == ["s-1", "l-1"]
    with pytest.raises(ValueError):
        load_golden()


def test_skipped_text_never_reaches_json_loads(tmp_path: Path, monkeypatch) -> None:
    real, seen = json.loads, []

    def spy(text, *args, **kwargs):
        seen.append(text)
        return real(text, *args, **kwargs)

    monkeypatch.setattr(golden.json, "loads", spy)
    path = tmp_path / "local.jsonl"
    path.write_bytes(dumps(row("d-1")) + b"\n" + BROKEN_FINAL.encode())
    load_cases(path, skip_splits=READ_ONLY_SKIP)
    replace_cases(path, {"d-1": reviewed("d-1")})
    texts = [t if isinstance(t, str) else t.decode() for t in seen]
    assert texts and not any(PRIVATE in text for text in texts)


# --- replace_cases: the line-level writer ---

ODD_FINAL = (
    b'{ "split" : "holdout2",  "id":"final-odd", "q": "' + PRIVATE.encode() + b'" , "x":[1,2] }  \n'
)
ODD_TEST = (
    b'{"split":"test","id":"t-1","question":"q?","expected_outcome":"answer",'
    b'"expected_issue_type":"appeal","expected_sections":[],"must_not_cite":[],"notes":"",'
    b'"source":"seed","reviewed":true}   \n'  # other key order, trailing spaces
)
DEV_1 = dumps(row("d-1")) + b"\n"
DEV_2_CRLF = dumps(row("d-2")) + b"\r\n"
DEV_3_NO_EOL = dumps(row("d-3"))  # the last line has no line ending at all
LINES = [DEV_1, ODD_FINAL, b"\n", ODD_TEST, b"# not json, kept as is\n", DEV_2_CRLF, DEV_3_NO_EOL]


@pytest.fixture
def messy(tmp_path: Path) -> Path:
    path = tmp_path / "golden_local.jsonl"
    path.write_bytes(b"".join(LINES))
    return path


def test_only_the_changed_line_changes_and_everything_else_is_byte_identical(messy) -> None:
    replace_cases(messy, {"d-2": reviewed("d-2")})
    new_line = json.dumps(reviewed("d-2").to_dict(), ensure_ascii=False).encode() + b"\r\n"
    assert messy.read_bytes() == b"".join(
        new_line if line is DEV_2_CRLF else line for line in LINES
    )
    assert not messy.with_suffix(".jsonl.tmp").exists()  # no temp file left behind


def test_the_last_line_without_a_line_ending_stays_without_one(messy) -> None:
    replace_cases(messy, {"d-3": reviewed("d-3")})
    data = messy.read_bytes()
    assert not data.endswith(b"\n") and data.startswith(b"".join(LINES[:-1]))
    assert json.loads(data.splitlines()[-1])["issue_type_reviewed"] is True


def test_several_cases_are_replaced_in_one_write_and_order_is_kept(messy) -> None:
    replace_cases(messy, {"d-1": reviewed("d-1"), "d-3": reviewed("d-3", "other")})
    lines = messy.read_bytes().splitlines(keepends=True)
    assert len(lines) == len(LINES)
    assert lines[1:6] == LINES[1:6]  # everything between the two changes is untouched
    assert json.loads(lines[0])["expected_issue_type"] == "fees"
    assert json.loads(lines[6])["expected_issue_type"] == "other"


def test_a_skipped_split_cannot_be_replaced_and_nothing_is_written(messy) -> None:
    before = messy.read_bytes()
    final = replace(parse_case(row("final-odd", "holdout2")), expected_issue_type="fees")
    with pytest.raises(ValueError, match="final-odd"):
        replace_cases(messy, {"final-odd": final})
    assert messy.read_bytes() == before


def test_an_unknown_id_raises_before_anything_is_written(messy) -> None:
    before = messy.read_bytes()
    with pytest.raises(ValueError, match="nope"):
        replace_cases(messy, {"d-1": reviewed("d-1"), "nope": reviewed("d-2")})
    assert messy.read_bytes() == before  # not even the valid half of the request


def test_a_failed_swap_leaves_the_file_intact_and_cleans_the_temp_file(messy, monkeypatch) -> None:
    before = messy.read_bytes()

    def broken_replace(src, dst) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("eval.golden.os.replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        replace_cases(messy, {"d-1": reviewed("d-1")})
    assert messy.read_bytes() == before
    assert not messy.with_suffix(".jsonl.tmp").exists()


def test_a_failed_temp_write_leaves_the_file_intact(messy, monkeypatch) -> None:
    before = messy.read_bytes()

    def broken_write(self, data) -> int:
        raise OSError("no space left")

    monkeypatch.setattr(Path, "write_bytes", broken_write)
    with pytest.raises(OSError, match="no space"):
        replace_cases(messy, {"d-1": reviewed("d-1")})
    monkeypatch.undo()
    assert messy.read_bytes() == before


def test_the_default_is_to_refuse_holdout2_and_an_explicit_empty_skip_allows_it(tmp_path) -> None:
    path = tmp_path / "local.jsonl"
    path.write_bytes(dumps(row("final-1", "holdout2")) + b"\n")
    with pytest.raises(ValueError):
        replace_cases(path, {"final-1": reviewed("final-1")})
    replace_cases(path, {"final-1": reviewed("final-1")}, skip_splits=())  # deliberate, explicit
    assert json.loads(path.read_bytes())["issue_type_reviewed"] is True
