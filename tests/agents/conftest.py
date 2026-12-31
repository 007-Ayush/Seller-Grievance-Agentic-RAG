"""Agent tests use no database, no LLM and no Ollama (see tests/parsing/conftest.py)."""

from collections.abc import Callable
from pathlib import Path

import pytest

from rag.settings import RagSettings
from tests.parsing.conftest import _clean_tables, _schema  # noqa: F401  (autouse overrides)


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., RagSettings]:
    """`make_settings(gate1_enforce=True)`: the agent defaults, immune to the developer's .env."""

    def build(**overrides: object) -> RagSettings:
        values: dict[str, object] = {
            "theta_step": 0.9,
            "gate1_enforce": False,
            "agent_max_rounds": 3,
            "agent_token_cap": 6000,
            "agent_wall_clock_s": 90.0,
            "trace_dir": tmp_path / "traces",
        }
        return RagSettings(**{**values, **overrides})

    return build
