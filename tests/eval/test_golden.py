"""The committed golden set parses, and the schema checks reject bad rows."""

import pytest

from eval import calibrate_gate
from eval.golden import (
    GOLDEN_PATH,
    MAX_TEXT_CHARS,
    SPLITS,
    TUNING_SPLITS,
    load_cases,
    parse_case,
    split_for,
)
from eval.run import select_cases


def test_golden_seed_rows_follow_the_schema() -> None:
    cases = load_cases(GOLDEN_PATH)
    ids = [case.id for case in cases]
    assert ids == [f"seed-{number:02d}" for number in range(1, 15)]  # 14 unique seed ids
    for case in cases:
        assert case.split in TUNING_SPLITS and case.split == split_for(case.id)
        assert case.reviewed and case.source == "seed"
        assert case.source_text is None  # real text never goes into the committed file
        assert len(case.question) < MAX_TEXT_CHARS and len(case.notes) < MAX_TEXT_CHARS
        if case.expected_outcome == "abstain":
            assert not case.expected_sections
    assert {case.split for case in cases} == set(TUNING_SPLITS)  # both halves are used
    row = cases[0].to_dict()
    assert parse_case(row).to_dict() == row  # the file format round-trips

    holdout = parse_case({**row, "id": "fresh-1", "split": "holdout"})
    assert holdout.split == "holdout" and "holdout" in SPLITS
    assert [c.id for c in select_cases([holdout, *cases], "all", None)] == [c.id for c in cases]
    assert [c.id for c in select_cases([holdout, *cases], "holdout", None)] == ["fresh-1"]

    final = parse_case({**row, "id": "fresh-2", "split": "holdout2"})  # the unseen final split
    assert "holdout2" in SPLITS and "holdout2" not in TUNING_SPLITS
    assert [c.id for c in select_cases([final, holdout, *cases], "all", None)] == [
        c.id for c in cases
    ]
    assert [c.id for c in select_cases([final, holdout, *cases], "holdout2", None)] == ["fresh-2"]
    with pytest.raises(SystemExit):  # the calibration tools never accept a holdout split
        calibrate_gate.main(["--split", "holdout2"])
    with pytest.raises(ValueError):
        parse_case({**row, "split": "validation"})

    for broken in (
        {**row, "expected_outcome": "maybe"},
        {**row, "question": "x" * MAX_TEXT_CHARS * 2},
        {**row, "expected_sections": [{"section": "no doc"}]},
        {**row, "source_text": "real text"},  # only llm_draft cases may carry source text
        {key: value for key, value in row.items() if key != "reviewed"},
    ):
        with pytest.raises(ValueError):
            parse_case(broken)
