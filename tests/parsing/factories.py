"""Builders for tiny documents and throw-away corpora used by the data-management tests."""

from dataclasses import dataclass
from pathlib import Path

from rag.corpus.inventory import SCOPE_DIRS, CorpusPaths
from rag.corpus.sources import HEADER, SEPARATOR
from rag.parsing.cli import process
from rag.parsing.files import list_documents
from rag.parsing.models import Block, ParsedDocument

# 44 words: long enough to be flagged by the near-duplicate detector.
SHARED_PARAGRAPH = (
    "If you disagree with the decision you can submit one appeal within thirty days of the "
    "notice, include the order number and any supporting evidence, and wait for a written "
    "answer from the review team before you contact support about the same case again."
)


def block(text: str, kind: str = "paragraph", path: str = "1. Scope", **meta: object) -> Block:
    return Block(kind, text, [path], 1, 1, dict(meta))


def good_doc(**overrides: object) -> ParsedDocument:
    """A document that passes every quality gate; override fields to break one gate."""
    blocks = [Block("heading", "1. Scope", ["1. Scope"], 1, 1, {"level": 2})]
    blocks += [block(f"Paragraph number {i} says something useful.") for i in range(5)]
    fields: dict[str, object] = {
        "source_file": "guide.pdf",
        "title": "A Guide",
        "doc_type": "guide",
        "doc_id": "guide__a-guide__2026-01-01",
        "last_updated": "2026-01-01",
        "version_label": "2026-01-01",
        "blocks": blocks,
        "doc_family": "a-guide",
        "version": "2026-01-01",
    }
    return ParsedDocument(**{**fields, **overrides})


def md_document(
    doc_id: str = "acme-policy-2026-01-15",
    *,
    title: str = "Acme Policy",
    doc_type: str = "policy",
    version: str = "1.0",
    effective_date: str = "2026-01-15",
    synthetic: bool = True,
    extra: str = "",
    body: str | None = None,
) -> str:
    front = [
        f"doc_id: {doc_id}",
        f"title: {title}",
        f"doc_type: {doc_type}",
        f"version: '{version}'",
        f"effective_date: {effective_date}",
        f"synthetic: {str(synthetic).lower()}",
    ]
    if extra:
        front.append(extra)
    body = body if body is not None else _DEFAULT_BODY.format(shared=SHARED_PARAGRAPH)
    return "---\n" + "\n".join(front) + f"\n---\n\n# {title}\n\n{body}"


_DEFAULT_BODY = """## 1. Scope

(a) **First.** The first clause applies to every seller.

(b) **Second.** The second clause has steps:

- (i) do the first step;
- (ii) do the second step.

## 2. Appeals

{shared}

Another short paragraph.
"""


@dataclass
class TmpCorpus:
    """A throw-away corpus + SOURCES.md + cache under `base`."""

    paths: CorpusPaths

    @classmethod
    def create(cls, base: Path) -> "TmpCorpus":
        paths = CorpusPaths.under(base)
        for folder in SCOPE_DIRS:
            (paths.root / folder).mkdir(parents=True)
        return cls(paths)

    def add(self, name: str, text: str | bytes, folder: str = "synthetic") -> Path:
        path = self.paths.root / folder / name
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8")
        return path

    def write_sources(
        self, names: list[str], url: str = "https://example.com/x", terms: str = "Y"
    ) -> None:
        """A SOURCES.md with one fully filled-in row per name."""
        rows = [f"| `{n}` | T | policy | {url} | 2026-01-20 | v1 | {terms} | |" for n in names]
        text = "# Sources\n\n" + "\n".join([HEADER, SEPARATOR, *rows]) + "\n"
        self.paths.sources.write_text(text, encoding="utf-8")

    def parse_all(self) -> None:
        paths = [p for folder in SCOPE_DIRS for p in list_documents(self.paths.root / folder)]
        process(paths, self.paths.parsed_dir)
