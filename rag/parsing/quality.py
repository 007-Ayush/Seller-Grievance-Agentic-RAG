"""Quality gates: cheap, deterministic checks on a parsed document.

Errors fail the run (non-zero exit from `python -m rag.parsing`); warnings are for review.
These are not the parser's own warnings (`ParsedDocument.warnings`): those describe what the
parser noticed while reading, the gates judge whether the finished document is fit to chunk.
"""

from collections import Counter
from dataclasses import dataclass, field

from rag.constants import REAL
from rag.parsing.cleaner import CHROME_WORDS
from rag.parsing.models import ParsedDocument
from rag.parsing.registry import lookup

MIN_BLOCKS = 5
MIN_ROWS = 2  # a table with fewer rows is probably a mis-detected grid
MAX_BLOCK_WORDS = 1200  # a longer block cannot be one chunk: a hint for the chunker
_MAX_LISTED = 3


@dataclass
class QualityReport:
    doc_id: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        return "FAIL" if self.errors else "warn" if self.warnings else "ok"


def _title_missing(doc: ParsedDocument) -> bool:
    return not doc.title.strip() or any(w.startswith("no title found") for w in doc.warnings)


def _requires_last_updated(doc: ParsedDocument) -> bool:
    """Learn guides carry 'Last updated on ...'; the registry exempts the Terms of Use."""
    return doc.scope == REAL and lookup(doc.source_file)[0].requires_last_updated


def _chrome_hits(doc: ParsedDocument) -> list[str]:
    return [
        f"{word!r} on p{block.page_start}"
        for block in doc.blocks
        for word in CHROME_WORDS
        if word in block.text
    ]


def _listed(items: list[str]) -> str:
    shown = ", ".join(items[:_MAX_LISTED])
    return shown + (f" (+{len(items) - _MAX_LISTED} more)" if len(items) > _MAX_LISTED else "")


def check_document(doc: ParsedDocument) -> QualityReport:
    report = QualityReport(doc.doc_id)
    if _title_missing(doc):
        report.errors.append("title missing")
    if len(doc.blocks) < MIN_BLOCKS:
        report.errors.append(f"only {len(doc.blocks)} blocks (minimum {MIN_BLOCKS})")
    if hits := _chrome_hits(doc):
        report.errors.append(f"web-page chrome left in the text: {_listed(hits)}")
    if not doc.last_updated and _requires_last_updated(doc):
        report.warnings.append("no last_updated date")
    thin = [str(t.get("title", t.get("id"))) for t in doc.tables if t.get("rows", 0) < MIN_ROWS]
    if thin:
        report.warnings.append(f"table with fewer than {MIN_ROWS} rows: {_listed(thin)}")
    if doc.empty_faq_count():
        report.warnings.append(f"{doc.empty_faq_count()} FAQ question(s) with an empty answer")
    long_blocks = [
        f"block {i} ({len(b.text.split())} words)"
        for i, b in enumerate(doc.blocks)
        if len(b.text.split()) > MAX_BLOCK_WORDS
    ]
    if long_blocks:
        report.warnings.append(f"block over {MAX_BLOCK_WORDS} words: {_listed(long_blocks)}")
    return report


def check_documents(docs: list[ParsedDocument]) -> list[QualityReport]:
    """Per-document gates plus the one cross-document gate: doc_id must be unique."""
    reports = [check_document(doc) for doc in docs]
    counts = Counter(doc.doc_id for doc in docs)
    for doc, report in zip(docs, reports, strict=True):
        if counts[doc.doc_id] > 1:
            others = sorted(d.source_file for d in docs if d.doc_id == doc.doc_id)
            report.errors.append(f"duplicate doc_id shared by: {', '.join(others)}")
    return reports
