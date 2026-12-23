"""Command line: parse the corpus (real PDFs, synthetic Markdown) to JSON + Markdown per document.

Unchanged documents are skipped (parse cache); every document then goes through the quality
gates. The exit code is non-zero when any gate reports an error.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from rag.parsing.cache import CACHED, PARSED, load_cache, parse_cached
from rag.parsing.files import list_documents
from rag.parsing.models import ParsedDocument
from rag.parsing.quality import QualityReport, check_documents

DEFAULT_SRCS = ("data/corpus/real", "data/corpus/synthetic")
DEFAULT_OUT = "data/cache/parsed"

COLUMNS = (
    "document",
    "pages",
    "blocks",
    "tables",
    "rows",
    "warns",
    "infos",
    "empty FAQs",
    "cache",
    "gates",
)


@dataclass
class DocResult:
    doc: ParsedDocument
    status: str  # 'cached' | 'parsed'
    quality: QualityReport


def _resolve(names: list[str], srcs: list[Path]) -> list[Path]:
    if not names:
        return [p for src in srcs for p in list_documents(src)]
    found: list[Path] = []
    for name in names:
        direct = Path(name)
        candidates = [direct, *(src / name for src in srcs)]
        found.append(next((c for c in candidates if c.is_file()), direct))
    return found


def process(paths: list[Path], out_dir: Path, *, force: bool = False) -> list[DocResult]:
    """Parse (or reuse the cache for) every path, then run the quality gates over all of them."""
    cache = load_cache(out_dir)
    parsed = [parse_cached(path, out_dir, cache, force=force) for path in paths]
    reports = check_documents([doc for doc, _ in parsed])
    return [DocResult(doc, status, rep) for (doc, status), rep in zip(parsed, reports, strict=True)]


def summary_row(result: DocResult) -> tuple[str, ...]:
    doc = result.doc
    return (
        doc.doc_id,
        str(doc.page_count),
        str(len(doc.blocks)),
        str(len(doc.tables)),
        str(len(doc.table_rows())),
        str(len(doc.warnings)),
        str(len(doc.infos)),
        str(doc.empty_faq_count()),
        result.status,
        result.quality.status,
    )


def format_table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(r[i]) for r in [COLUMNS, *rows]) for i in range(len(COLUMNS))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in rows]
    header = "  ".join(c.ljust(w) for c, w in zip(COLUMNS, widths, strict=True))
    return "\n".join([header, "  ".join("-" * w for w in widths), *lines])


def _print_report(results: list[DocResult]) -> None:
    print(format_table([summary_row(r) for r in results]))
    for r in results:
        for error in r.quality.errors:
            print(f"GATE-ERROR [{r.doc.doc_id}] {error}")
        for warning in r.quality.warnings:
            print(f"GATE-WARN  [{r.doc.doc_id}] {warning}")
        for warning in r.doc.warnings:
            print(f"WARN [{r.doc.doc_id}] {warning}")
        for info in r.doc.infos:
            print(f"INFO [{r.doc.doc_id}] {info}")
    statuses = [r.quality.status for r in results]
    print(
        f"\n{len(results)} documents: "
        f"{sum(r.status == PARSED for r in results)} parsed, "
        f"{sum(r.status == CACHED for r in results)} cached. "
        f"Gates: {statuses.count('ok')} ok, {statuses.count('warn')} warn, "
        f"{statuses.count('FAIL')} FAIL"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.parsing", description=__doc__)
    parser.add_argument(
        "--src",
        action="append",
        help=f"folder holding source documents (repeatable; default: {', '.join(DEFAULT_SRCS)})",
    )
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder for <doc_id>.json / .md")
    parser.add_argument("--force", action="store_true", help="re-parse even if the cache is fresh")
    parser.add_argument("files", nargs="*", help="document names (relative to --src) or paths")
    args = parser.parse_args(argv)

    srcs = [Path(s) for s in (args.src or DEFAULT_SRCS)]
    paths = _resolve(args.files, srcs)
    if not paths:
        print(f"no documents found in {', '.join(map(str, srcs))}", file=sys.stderr)
        return 1
    results = process(paths, Path(args.out), force=args.force)
    _print_report(results)
    return 1 if any(r.quality.errors for r in results) else 0
