"""Retrieval tests use no database (see tests/parsing/conftest.py for the same override)."""

from pathlib import Path

import pytest

from rag.settings import RagSettings
from tests.parsing.conftest import _clean_tables, _schema  # noqa: F401  (autouse overrides)


@pytest.fixture
def settings(tmp_path: Path) -> RagSettings:
    """Every index/cache path below `tmp_path`; model downloads are never involved."""
    return RagSettings(
        qdrant_path=tmp_path / "qdrant",
        index_dir=tmp_path / "index",
        embed_cache_dir=tmp_path / "embeddings",
        model_cache_dir=tmp_path / "models",
    )
