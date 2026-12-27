"""Fixtures for the chunking tests (no database needed; see tests/parsing/conftest.py)."""

from pathlib import Path

import pytest

from rag.chunking import ChunkConfig
from rag.corpus.inventory import CorpusPaths

# Re-used on purpose: the parent tests/conftest.py registers autouse database fixtures that
# the parsing conftest already shadows with no-ops. `corpus` is the parsed real corpus.
from tests.parsing.conftest import _clean_tables, _schema, corpus  # noqa: F401


@pytest.fixture
def tmp_config(tmp_path: Path) -> ChunkConfig:
    """Default chunk settings with every path below `tmp_path`."""
    return ChunkConfig(paths=CorpusPaths.under(tmp_path))
