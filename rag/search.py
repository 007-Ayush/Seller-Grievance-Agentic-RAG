"""`python -m rag.search "query"`: ranked clauses from the local index (no LLM, just retrieval)."""

import argparse
import sys

from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.retrieval.index import IndexProblem, load_index
from rag.retrieval.query import is_procedural, query_for_mode
from rag.retrieval.search import SCOPES, Hit, SearchFilter, search
from rag.settings import get_settings

SNIPPET_CHARS = 200


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.search", description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "basic"], default="hybrid")
    parser.add_argument("--scope", choices=SCOPES, default="real")
    parser.add_argument("--doc-type", default=None, help="only search documents of this doc_type")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--text", action="store_true", help="print the full chunk text")
    parser.add_argument(
        "--no-expand", action="store_true", help="hybrid: do not add sibling steps of found steps"
    )
    parser.add_argument(
        "--no-synonyms", action="store_true", help="hybrid: do not add policy terms to the query"
    )
    return parser


def format_hit(hit: Hit, full_text: bool) -> str:
    """One numbered result block (prints chunk text: local terminal use only)."""
    chunk = hit.chunk
    section = " > ".join(chunk.section_path)
    updated = chunk.last_updated or chunk.effective_date or "n/a"
    score = "expanded step" if hit.expanded else f"{hit.score:.4f}"
    header = f"{hit.rank:>2}. {score}  {chunk.doc_title}"
    detail = f"    {section}  [ref {chunk.clause_ref or '-'}]  {chunk.kind}  updated {updated}"
    body = " ".join(chunk.text.split())
    if full_text:
        body = chunk.text
    elif len(body) > SNIPPET_CHARS:
        body = body[:SNIPPET_CHARS].rstrip() + "..."
    return "\n".join([header, detail, "    " + body.replace("\n", "\n    ")])


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = get_settings()
    provider = index = None
    try:
        provider = get_embedding_provider(settings)
        index = load_index(settings, expected_model=provider.model_name)
        flt = SearchFilter(scope=args.scope, doc_type=args.doc_type)
        synonyms = settings.query_synonyms and not args.no_synonyms
        query = query_for_mode(args.query, args.mode, synonyms)
        hits = search(
            index,
            provider,
            query.search_text,
            settings,
            mode=args.mode,
            flt=flt,
            top_k=args.top_k,
            expand=False if args.no_expand else None,
            procedure_first=is_procedural(args.query),
        )
    except (IndexProblem, EmbeddingUnavailable, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if index is not None:
            index.close()
        if provider is not None:
            provider.close()
    if not hits:
        print(f"No results ({args.mode}, scope {args.scope}).")
        return 0
    print(f"{len(hits)} results ({args.mode}, scope {args.scope})")
    if query.added_terms:
        print(f"search terms added: {' '.join(query.added_terms)}")
    print()
    print("\n\n".join(format_hit(hit, args.text) for hit in hits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
