"""Parsing layer: clean chrome, rebuild tables by position, emit structured blocks.

PDFs (the real corpus) and Markdown with front matter (the synthetic corpus) both become a
`ParsedDocument`. Uses only the standard library and PyMuPDF.
"""

from rag.parsing.dispatch import parse_file
from rag.parsing.md_parser import parse_markdown
from rag.parsing.models import PARSER_VERSION, SCHEMA_VERSION, Block, ParsedDocument
from rag.parsing.pdf_parser import parse_pdf

__all__ = [
    "PARSER_VERSION",
    "SCHEMA_VERSION",
    "Block",
    "ParsedDocument",
    "parse_file",
    "parse_markdown",
    "parse_pdf",
]
