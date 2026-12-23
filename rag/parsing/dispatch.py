"""Dispatch: parse one file by its suffix (.pdf / .md)."""

from pathlib import Path

from rag.parsing.md_parser import parse_markdown
from rag.parsing.models import ParsedDocument
from rag.parsing.pdf_parser import parse_pdf


def parse_file(path: str | Path) -> ParsedDocument:
    """Parse a corpus document. Raises ValueError for a suffix the parsers do not handle."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix == ".md":
        return parse_markdown(path)
    raise ValueError(f"{path.name}: unsupported file type {suffix!r} (expected .pdf or .md)")
