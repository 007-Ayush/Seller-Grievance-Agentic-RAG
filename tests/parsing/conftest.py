"""Fixtures for the parser tests.

The parser is pure PDF-in / data-out, so these tests must not need Postgres. The parent
`tests/conftest.py` registers two *autouse* fixtures that connect to the test database; we
shadow both with no-ops here (a fixture defined closer to the test wins).
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from rag.parsing import ParsedDocument, parse_pdf
from tests.parsing import pdf_factory
from tests.parsing.corpus_paths import CORPUS_DIR, corpus_present


@pytest.fixture(scope="session", autouse=True)
def _schema() -> Iterator[None]:
    """Override of the DB schema fixture: parser tests need no database."""
    yield


@pytest.fixture(autouse=True)
def _clean_tables() -> None:
    """Override of the DB truncation fixture: parser tests need no database."""


@pytest.fixture
def chrome_doc(tmp_path: Path) -> ParsedDocument:
    return parse_pdf(pdf_factory.chrome_guide(tmp_path / "chrome.pdf"))


@pytest.fixture
def tri_state_doc(tmp_path: Path) -> ParsedDocument:
    return parse_pdf(pdf_factory.tri_state_guide(tmp_path / "tri_state.pdf"))


@pytest.fixture
def split_table_doc(tmp_path: Path) -> ParsedDocument:
    return parse_pdf(pdf_factory.split_table_guide(tmp_path / "split_table.pdf"))


@pytest.fixture
def callout_doc(tmp_path: Path) -> ParsedDocument:
    return parse_pdf(pdf_factory.callout_guide(tmp_path / "callout.pdf"))


@pytest.fixture
def wrapped_doc(tmp_path: Path) -> ParsedDocument:
    return parse_pdf(pdf_factory.wrapped_boundary_guide(tmp_path / "wrapped.pdf"))


@pytest.fixture(scope="session")
def corpus() -> dict[str, ParsedDocument]:
    """Every real PDF parsed once, keyed by doc_id (empty when the corpus is absent)."""
    if not corpus_present:
        return {}
    docs = [parse_pdf(path) for path in sorted(CORPUS_DIR.glob("*.pdf"))]
    return {doc.doc_id: doc for doc in docs}
