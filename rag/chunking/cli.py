"""`python -m rag.chunking <build|stats|show|anomalies>`.

By default only counts and ids are printed. `show` prints chunk text: for local terminal use,
never paste its output into committed files (the real corpus is local-only).
"""

import argparse
import statistics
from collections import Counter

from rag.chunking.anomalies import ERROR, WARN, Anomaly, errors, find_anomalies
from rag.chunking.cache import BUILT, CACHED
from rag.chunking.config import ChunkConfig
from rag.chunking.corpus import CorpusChunking, chunk_corpus_report
from rag.chunking.models import CHUNK_KINDS, ChunkedDocument
from rag.constants import DOC_SCOPES

STATS_COLUMNS = (
    "document",
    "chunks",
    *CHUNK_KINDS,
    "tok min",
    "tok med",
    "tok max",
    "boilerplate",
    "errors",
    "warns",
)


def _format_table(columns: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(r[i]) for r in [columns, *rows]) for i in range(len(columns))]
    header = "  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True))
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows]
    return "\n".join([header, "  ".join("-" * w for w in widths), *lines])


def _config(args: argparse.Namespace) -> ChunkConfig:
    return ChunkConfig(
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        min_tokens=args.min_tokens,
    )


def _run(args: argparse.Namespace) -> tuple[ChunkConfig, CorpusChunking]:
    config = _config(args)
    result = chunk_corpus_report(config, scope=args.scope, force=getattr(args, "force", False))
    for doc_id, reasons in sorted(result.skipped.items()):
        print(f"SKIPPED [{doc_id}] " + "; ".join(reasons))
    return config, result


def _stats_row(doc: ChunkedDocument, found: list[Anomaly]) -> tuple[str, ...]:
    kinds = Counter(c.kind for c in doc.chunks)
    sizes = sorted(c.token_count for c in doc.chunks) or [0]
    mine = [a for a in found if a.doc_id == doc.doc_id]
    return (
        doc.doc_id,
        str(len(doc.chunks)),
        *(str(kinds[kind]) for kind in CHUNK_KINDS),
        str(sizes[0]),
        str(round(statistics.median(sizes))),
        str(sizes[-1]),
        str(sum(c.boilerplate for c in doc.chunks)),
        str(sum(a.level == ERROR for a in mine)),
        str(sum(a.level == WARN for a in mine)),
    )


def _cmd_build(args: argparse.Namespace) -> int:
    _, result = _run(args)
    counts = Counter(result.status.values())
    total = sum(len(d.chunks) for d in result.documents.values())
    print(
        f"{len(result.documents)} documents, {total} chunks: "
        f"{counts[BUILT]} built, {counts[CACHED]} cached, {len(result.skipped)} skipped"
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    config, result = _run(args)
    found = find_anomalies(result.documents, config)
    rows = [_stats_row(doc, found) for doc in result.documents.values()]
    print(_format_table(STATS_COLUMNS, rows))
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    _, result = _run(args)
    exact = [d for d in result.documents if d == args.doc]
    matches = exact or [d for d in result.documents if args.doc in d]
    if len(matches) != 1:
        print(f"--doc {args.doc!r} matches {len(matches)} documents: {', '.join(matches) or '-'}")
        return 2
    document = result.documents[matches[0]]
    print(f"{document.doc_id}: {len(document.chunks)} chunks, {len(document.parents)} sections")
    for chunk in document.chunks[: args.n]:
        path = " > ".join(chunk.section_path)
        print(f"\n--- {chunk.chunk_id}  {chunk.kind}  ref={chunk.clause_ref}  {path}")
        print(f"    tokens={chunk.token_count} part={chunk.part}/{chunk.parts} flags={chunk.flags}")
        print(chunk.text)
    return 0


def _cmd_anomalies(args: argparse.Namespace) -> int:
    config, result = _run(args)
    found = find_anomalies(result.documents, config)
    for item in found:
        print(f"{item.level.upper():5} [{item.doc_id}] {item.code} {item.chunk_id}")
    print(f"{len(errors(found))} error(s), {len(found) - len(errors(found))} warning(s)")
    return 1 if errors(found) else 0


def main(argv: list[str] | None = None) -> int:
    defaults = ChunkConfig()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--scope", choices=DOC_SCOPES, help="only this corpus scope")
    common.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    common.add_argument("--overlap-tokens", type=int, default=defaults.overlap_tokens)
    common.add_argument("--min-tokens", type=int, default=defaults.min_tokens)

    parser = argparse.ArgumentParser(prog="python -m rag.chunking", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", parents=[common], help="chunk the corpus (uses the cache)")
    build.add_argument("--force", action="store_true", help="rebuild even if the cache is fresh")
    build.set_defaults(run=_cmd_build)
    stats = sub.add_parser("stats", parents=[common], help="per-document chunk statistics")
    stats.set_defaults(run=_cmd_stats)
    show = sub.add_parser("show", parents=[common], help="print the chunks of one document")
    show.add_argument("--doc", required=True, help="doc_id, or a substring of exactly one")
    show.add_argument("--n", type=int, default=5, help="how many chunks to print (default 5)")
    show.set_defaults(run=_cmd_show)
    check = sub.add_parser("anomalies", parents=[common], help="list chunking anomalies")
    check.set_defaults(run=_cmd_anomalies)
    args = parser.parse_args(argv)
    return args.run(args)
