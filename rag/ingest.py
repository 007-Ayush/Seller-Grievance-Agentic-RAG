"""`python -m rag.ingest`: chunk the corpus, embed new chunks, rebuild the search index.

Builds two Qdrant collections: `chunks` (clause-aware chunks, plus the BM25 file) for hybrid
search and `chunks_fixed` (fixed-size windows) for the basic-RAG baseline.

Idempotent: chunks come from the chunk caches and vectors from the embedding cache, so a re-run
only embeds chunks whose text changed. The index itself is rebuilt every time.
"""

import argparse
import sys
import time
from collections import Counter

from rag.chunking import ChunkConfig, chunk_corpus_report
from rag.chunking.fixed import chunk_corpus_fixed
from rag.chunking.models import Chunk
from rag.constants import ALL, DOC_SCOPES, SCOPES
from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.retrieval.index import (
    IndexProblem,
    build_fixed_index,
    build_index,
    require_dependencies,
)
from rag.settings import get_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.ingest", description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, default=ALL)
    parser.add_argument(
        "--rebuild", action="store_true", help="ignore the chunk cache and re-chunk everything"
    )
    return parser


def _progress(done: int, total: int) -> None:
    print(f"\r  embedding new chunks: {done}/{total}", end="", flush=True)


def _summary(chunks: list[Chunk], doc_count: int, elapsed: float, model: str, dim: int) -> None:
    per_scope = {scope: [c for c in chunks if c.scope == scope] for scope in DOC_SCOPES}
    print(f"\nIndexed {len(chunks)} chunks from {doc_count} documents in {elapsed:.1f}s")
    print(f"  model {model} (dim {dim})")
    print(f"  {'scope':<10}{'docs':>6}{'chunks':>8}{'boilerplate':>13}")
    for scope, items in per_scope.items():
        doc_count = len({c.doc_id for c in items})
        boilerplate = sum(c.boilerplate for c in items)
        print(f"  {scope:<10}{doc_count:>6}{len(items):>8}{boilerplate:>13}")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings, config = get_settings(), ChunkConfig()
    started = time.perf_counter()
    try:
        require_dependencies()
        report = chunk_corpus_report(
            config, scope=None if args.scope == ALL else args.scope, force=args.rebuild
        )
        status = Counter(report.status.values())
        print(f"Chunked {len(report.documents)} documents ({status['cached']} cached)")
        for doc_id, reasons in sorted(report.skipped.items()):
            print(f"  skipped {doc_id}: {reasons[0]}")
        chunks = [c for doc in report.documents.values() for c in doc.chunks]
        if not chunks:
            print("error: no chunks to index (run `python -m rag.parsing` first?)", file=sys.stderr)
            return 1
        scope = None if args.scope == ALL else args.scope
        fixed_chunks = chunk_corpus_fixed(config, scope=scope, force=args.rebuild)
        print(f"Fixed-size chunks: {len(fixed_chunks)}")
        embedder = get_embedding_provider(settings)
        try:
            vectors = embedder.embed_documents([c.embed_text for c in chunks], _progress)
            fixed_texts = [c.embed_text for c in fixed_chunks]
            fixed_vectors = embedder.embed_documents(fixed_texts, _progress)
        finally:
            embedder.close()
        if embedder.computed:
            print()
        print(f"  embeddings: {embedder.hits} from cache, {embedder.computed} newly embedded")
        info = build_index(chunks, vectors, embedder.model_name, config.fingerprint(), settings)
        info = build_fixed_index(fixed_chunks, fixed_vectors, settings)
    except (IndexProblem, EmbeddingUnavailable, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - started
    _summary(chunks, len(report.documents), elapsed, info.model, info.dim)
    print(f"  fixed-size baseline: {info.fixed_chunk_count} chunks in `{info.fixed_collection}`")
    if report.skipped:
        print(f"  {len(report.skipped)} documents skipped (see above)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
