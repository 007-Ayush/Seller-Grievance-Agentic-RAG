"""`python -m rag.ask --mode agentic` through `main()`; the existing modes stay as they were."""

import pytest

from rag.agents.constants import AGENTIC
from rag.ask import _parser, main
from rag.constants import MODES


def test_agentic_is_not_a_retrieval_mode() -> None:
    assert AGENTIC not in MODES  # eval and demo iterate MODES and must not start an agent


def test_agentic_mode_prints_trace_and_decision(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))
    assert main(["any text", "--mode", "agentic"]) == 0
    out = capsys.readouterr().out
    assert "Decision support only" in out
    assert "precheck" in out and "deliver" in out
    assert "Decision: deliver" in out
    assert "Trace written" not in out
    assert not (tmp_path / "traces").exists()  # no --trace, no file


def test_trace_flag_writes_the_jsonl_and_prints_its_path(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TRACE_DIR", str(tmp_path / "traces"))
    assert main(["private words [gap]", "--mode", "agentic", "--trace"]) == 0
    out = capsys.readouterr().out
    assert "Decision: handoff (reason LOW_RETRIEVAL)" in out
    assert "route_widened" in out
    (written,) = (tmp_path / "traces").glob("*.jsonl")
    assert f"Trace written to {written}" in out
    assert "private words" not in written.read_text()
    assert "private words" not in out


def test_trace_needs_the_agentic_mode(capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["any text", "--mode", "hybrid", "--trace"])
    assert stopped.value.code == 2
    assert "--trace only works with --mode agentic" in capsys.readouterr().err


def test_agentic_mode_needs_a_concrete_scope(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["any text", "--mode", "agentic", "--scope", "all"])
    assert "--scope real or synthetic" in capsys.readouterr().err


def test_existing_modes_are_still_choices() -> None:
    parser = _parser()
    for mode in MODES:
        assert parser.parse_args(["case", "--mode", mode]).mode == mode
