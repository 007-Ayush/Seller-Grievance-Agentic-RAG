"""`rag.cli_common`: the failure exit and the resource opening that four tools share."""

import argparse

import pytest

import rag.cli_common as cli_common
from rag.pipeline import AskError, AskResources


def test_open_or_report_prints_the_error_and_leaves_the_exit_code_to_the_caller(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(settings: object) -> AskResources:
        raise AskError("no index; run ingest first")

    monkeypatch.setattr(cli_common, "open_resources", broken)
    assert cli_common.open_or_report(cli_common.get_settings()) is None
    captured = capsys.readouterr()
    assert captured.err == "error: no index; run ingest first\n" and captured.out == ""

    opened = AskResources(provider=None, index=None, llm=None)
    monkeypatch.setattr(cli_common, "open_resources", lambda settings: opened)
    assert cli_common.open_or_report(cli_common.get_settings()) is opened
    assert cli_common.error_exit(RuntimeError("boom")) == 1
    assert capsys.readouterr().err == "error: boom\n"

    args = argparse.Namespace(no_rerank=True, no_floor=True, no_sufficiency=False)
    settings = cli_common.settings_for(args)
    assert not settings.rerank_enabled and not settings.retrieval_floor_enabled
