"""Generation tests use no database (see tests/retrieval/conftest.py for the same override)."""

from tests.parsing.conftest import _clean_tables, _schema  # noqa: F401  (autouse overrides)
