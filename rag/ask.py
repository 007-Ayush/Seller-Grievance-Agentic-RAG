"""`python -m rag.ask "case text"`: retrieve policy chunks, then a cited answer from a local LLM.

Two retrieval modes: `basic` (fixed-size chunks, dense top-5) and `hybrid` (clause-aware chunks,
BM25 + dense + RRF, top-8). Decision support only: the answer must be checked against its sources.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.generation import LLMUnavailable, get_llm
from rag.generation.answer import Answer, Citation, answer_case, build_context
from rag.retrieval.index import IndexProblem, load_index
from rag.retrieval.search import SCOPES, Hit, SearchFilter, search
from rag.settings import get_settings

BANNER = "Decision support only. Check the cited sources."
DEFAULT_K = {"basic": 5, "hybrid": 8}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.ask", description=__doc__)
    parser.add_argument("case", help="the seller's case, in plain words")
    parser.add_argument("--mode", choices=sorted(DEFAULT_K), default="hybrid")
    parser.add_argument("-k", "--top-k", type=int, default=None, help="chunks to retrieve")
    parser.add_argument("--scope", choices=SCOPES, default="real")
    parser.add_argument("--model", default=None, help="LLM for this run (default LLM_MODEL_MAIN)")
    parser.add_argument("--show-context", action="store_true", help="print what the LLM sees")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead")
    return parser


def format_citation(citation: Citation) -> str:
    """`Title > Section > Q: question [clause 6(c)] (updated 2026-01-15)`."""
    parts = [citation.doc_title, *citation.section_path]
    if citation.question:
        parts.append(f"Q: {citation.question}")
    text = " > ".join(parts)
    if citation.clause_ref:
        text += f" [clause {citation.clause_ref}]"
    return f"{text} (updated {citation.last_updated or 'n/a'})"


def format_sources(hits: Sequence[Hit]) -> str:
    lines = [f"Retrieved {len(hits)} chunks:"]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = " > ".join([chunk.doc_title, *chunk.section_path])
        lines.append(f"  C{number}  {where}")
    return "\n".join(lines)


def _bullets(items: list[str]) -> list[str]:
    return [f"  - {item}" for item in items] or ["  (none)"]


def format_answer(answer: Answer, mode: str) -> str:
    """The claims with their citations and quotes, gaps, and a one-line footer."""
    numbers: dict[str, int] = {}  # chunk_id -> source number, in order of first use
    lines = ["Answer"]
    for position, claim in enumerate(answer.claims, start=1):
        lines.append(f"{position}. {claim.text}")
        for citation in claim.citations:
            number = numbers.setdefault(citation.chunk_id, len(numbers) + 1)
            lines.append(f"   [{number}] {format_citation(citation)}")
        if claim.quote:
            lines.append(f'   quote: "{claim.quote}"')
        if claim.problem:
            lines.append(f"   ! {claim.problem}")
    if not answer.claims:
        lines.append("  (none)")
    lines += ["", "Not covered", *_bullets(answer.not_covered)]
    lines += ["", "Missing information", *_bullets(answer.missing_info)]
    tokens = f"{answer.prompt_tokens} in / {answer.completion_tokens} out"
    cache = "hit" if answer.cached else "miss"
    verified = f"{answer.claims_supported}/{answer.claims_total}"
    lines += [
        "",
        f"mode {mode} | model {answer.model} | tokens {tokens} | "
        f"{answer.latency_s:.1f}s | cache {cache} | claims verified {verified}",
    ]
    return "\n".join(lines)


def _as_json(args: argparse.Namespace, hits: Sequence[Hit], answer: Answer) -> str:
    sources = [
        {
            "label": f"C{number}",
            "chunk_id": hit.chunk.chunk_id,
            "doc_title": hit.chunk.doc_title,
            "section_path": hit.chunk.section_path,
            "score": hit.score,
        }
        for number, hit in enumerate(hits, start=1)
    ]
    payload = {
        "disclaimer": BANNER,
        "mode": args.mode,
        "scope": args.scope,
        "sources": sources,
        "answer": asdict(answer) | answer.stats(),
    }
    if args.show_context:
        payload["context"] = build_context(hits)
    return json.dumps(payload, indent=2)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = get_settings()
    top_k = args.top_k or DEFAULT_K[args.mode]
    provider = index = llm = None
    try:
        provider = get_embedding_provider(settings)
        index = load_index(settings, expected_model=provider.model_name)
        flt = SearchFilter(scope=args.scope)
        hits = search(index, provider, args.case, settings, mode=args.mode, flt=flt, top_k=top_k)
        if not hits:
            print(f"No relevant sources found ({args.mode}, scope {args.scope}); no answer given.")
            return 0
        if not args.json:
            print(f"{BANNER}\n\n{format_sources(hits)}\n")
            if args.show_context:
                print(f"--- context sent to the model ---\n{build_context(hits)}\n---\n")
        llm = get_llm(settings)
        answer = answer_case(
            args.case,
            hits,
            llm,
            max_context_chunks=top_k,
            model=args.model or settings.llm_model_main,
            prompt_version=settings.prompt_version,
        )
    except (
        IndexProblem,
        EmbeddingUnavailable,
        LLMUnavailable,
        NotImplementedError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        for resource in (llm, index, provider):
            if resource is not None:
                resource.close()
    if args.json:
        print(_as_json(args, hits, answer))
    elif answer.failed:
        print(f"Could not produce a valid answer: {answer.error}")
    else:
        print(format_answer(answer, args.mode))
    return 1 if answer.failed else 0


if __name__ == "__main__":
    sys.exit(main())
