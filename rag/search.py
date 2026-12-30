"""`python -m rag.search "query"`: ranked clauses from the local index (no LLM, just retrieval)."""

import argparse
import sys

from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.floor import FLOOR_HINT, FLOOR_NOTE, FLOOR_TITLE, BelowFloor, floor_for
from rag.gate import decide, describe_signals
from rag.retrieval.index import IndexProblem, load_index
from rag.retrieval.query import is_procedural, query_for_mode
from rag.retrieval.rerank import get_reranker
from rag.retrieval.search import EXPAND_MODES, SCOPES, Hit, SearchFilter, search_with_signals
from rag.settings import RagSettings, get_settings

SNIPPET_CHARS = 200


def add_expand_flags(parser: argparse.ArgumentParser) -> None:
    """`--expand procedural|always|off` and its alias `--no-expand` (shared with rag.ask)."""
    parser.add_argument(
        "--expand",
        choices=EXPAND_MODES,
        default=None,
        help="hybrid step expansion: only for how-to questions (default), always, or off",
    )
    parser.add_argument("--no-expand", action="store_true", help="same as --expand off")


def expand_override(args: argparse.Namespace) -> str | None:
    """The explicit expansion choice from the flags, or None to use the settings."""
    return "off" if args.no_expand else args.expand


def add_gate_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-gate` (shared with rag.ask): do not apply the confidence gate (hybrid only)."""
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="hybrid: do not apply the confidence gate (abstain when the evidence is weak)",
    )


def add_rerank_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-rerank` (shared with rag.ask, eval.run): keep the RRF order (hybrid only)."""
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="hybrid: do not rerank with the cross-encoder (keep the RRF order)",
    )


def add_floor_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-floor` (shared with rag.ask, eval.run): do not apply the relevance floor."""
    parser.add_argument(
        "--no-floor",
        action="store_true",
        help="basic and hybrid: do not block unrelated questions (hard relevance floor)",
    )


def add_sufficiency_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-sufficiency` (rag.ask, eval.run): show the model's verdict but keep its claims."""
    parser.add_argument(
        "--no-sufficiency",
        action="store_true",
        help="prompts with a verdict (answer_v7+): a 'no' is only displayed, claims are kept",
    )


def settings_for(args: argparse.Namespace) -> RagSettings:
    """The settings with the command-line switches applied (`--no-rerank`, `--no-floor`, ...)."""
    settings = get_settings()
    if getattr(args, "no_rerank", False):
        settings = settings.model_copy(update={"rerank_enabled": False})
    if getattr(args, "no_floor", False):
        settings = settings.model_copy(update={"retrieval_floor_enabled": False})
    if getattr(args, "no_sufficiency", False):
        settings = settings.model_copy(update={"sufficiency_abstain": False})
    return settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.search", description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "basic"], default="hybrid")
    parser.add_argument("--scope", choices=SCOPES, default="real")
    parser.add_argument("--doc-type", default=None, help="only search documents of this doc_type")
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--text", action="store_true", help="print the full chunk text")
    add_expand_flags(parser)
    add_gate_flag(parser)
    add_rerank_flag(parser)
    add_floor_flag(parser)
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
    if hit.rerank_score is not None:
        score += f" (rerank {hit.rerank_score:.2f})"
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
    settings = settings_for(args)
    provider = index = None
    notes: list[str] = []
    blocked: BelowFloor | None = None
    try:
        provider = get_embedding_provider(settings)
        index = load_index(settings, expected_model=provider.model_name)
        flt = SearchFilter(scope=args.scope, doc_type=args.doc_type)
        synonyms = settings.query_synonyms and not args.no_synonyms
        query = query_for_mode(args.query, args.mode, synonyms)
        use_rerank = args.mode == "hybrid" and settings.rerank_enabled
        hits, signals = search_with_signals(
            index,
            provider,
            query.search_text,
            settings,
            mode=args.mode,
            flt=flt,
            top_k=args.top_k,
            expand=expand_override(args),
            procedural=is_procedural(args.query),
            question=args.query,
            reranker=get_reranker(settings) if use_rerank else None,
            notes=notes,
            floor=floor_for(settings, args.mode),
        )
    except BelowFloor as exc:
        blocked, hits, signals = exc, [], None
    except (IndexProblem, EmbeddingUnavailable, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if index is not None:
            index.close()
        if provider is not None:
            provider.close()
    if blocked:
        print(f"{FLOOR_TITLE} ({args.mode}, scope {args.scope}): {blocked}")
        print(f"{FLOOR_NOTE} {FLOOR_HINT}")
        return 0
    if not hits:
        print(f"No results ({args.mode}, scope {args.scope}).")
        return 0
    print(f"{len(hits)} results ({args.mode}, scope {args.scope})")
    for note in notes:
        print(f"warning: {note}")
    if query.added_terms:
        print(f"search terms added: {' '.join(query.added_terms)}")
    if signals and not args.no_gate:
        gate = decide(signals, settings)
        verdict = f"the gate would abstain ({gate.reason})" if gate.abstain else "gate: passes"
        print(f"evidence: {describe_signals(signals)}\n{verdict}")
    print()
    print("\n\n".join(format_hit(hit, args.text) for hit in hits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
