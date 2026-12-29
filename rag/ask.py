"""`python -m rag.ask "case text"`: retrieve policy chunks, then a cited answer from a local LLM.

Two retrieval modes: `basic` (fixed-size chunks, dense top-5) and `hybrid` (clause-aware chunks,
BM25 + dense + RRF, top-8). Decision support only: the answer must be checked against its sources.
The work happens in `rag.pipeline.run_ask`; this module only parses arguments and prints.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from rag.generation.answer import Answer, build_context
from rag.generation.partial import progress
from rag.pipeline import (
    BANNER,
    DEFAULT_K,
    AskError,
    AskResult,
    result_payload,
    run_ask_stream,
)
from rag.retrieval.query import NormalizedQuery
from rag.retrieval.search import SCOPES, Hit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.ask", description=__doc__)
    parser.add_argument("case", help="the seller's case, in plain words")
    parser.add_argument("--mode", choices=sorted(DEFAULT_K), default="hybrid")
    parser.add_argument("-k", "--top-k", type=int, default=None, help="chunks to retrieve")
    parser.add_argument("--scope", choices=SCOPES, default="real")
    parser.add_argument("--model", default=None, help="LLM for this run (default LLM_MODEL_MAIN)")
    parser.add_argument("--show-context", action="store_true", help="print what the LLM sees")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead")
    parser.add_argument(
        "--stream", action="store_true", help="show the claims as the model writes them"
    )
    parser.add_argument(
        "--no-expand", action="store_true", help="hybrid: do not add sibling steps of found steps"
    )
    parser.add_argument(
        "--no-synonyms", action="store_true", help="hybrid: do not add policy terms to the search"
    )
    return parser


def format_sources(hits: Sequence[Hit]) -> str:
    expanded = sum(hit.expanded for hit in hits)
    extra = f" ({expanded} expanded steps)" if expanded else ""
    lines = [f"Retrieved {len(hits)} chunks{extra}:"]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = " > ".join([chunk.doc_title, *chunk.section_path])
        label = "  (expanded step)" if hit.expanded else ""
        lines.append(f"  C{number}  {where}{label}")
    return "\n".join(lines)


def format_reading(query: NormalizedQuery) -> str:
    """'Interpreted as' and 'Search terms added' lines; empty when the query was not changed."""
    lines = []
    if query.interpretations:
        lines.append("Interpreted as: " + "; ".join(query.interpretations))
    if query.added_terms:
        lines.append("Search terms added: " + " ".join(query.added_terms))
    return "\n".join(lines)


def _bullets(items: list[str]) -> list[str]:
    return [f"  - {item}" for item in items] or ["  (none)"]


def format_answer(answer: Answer, mode: str) -> str:
    """The claims with their citations and quotes, gaps, and a one-line footer."""
    numbers = answer.source_numbers()
    lines = ["Answer"]
    for position, claim in enumerate(answer.claims, start=1):
        lines.append(f"{position}. {claim.text}")
        for citation in claim.citations:
            lines.append(f"   [{numbers[citation.chunk_id]}] {citation.describe()}")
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


def _print_result(result: AskResult, args: argparse.Namespace) -> None:
    if args.json:
        print(json.dumps(result_payload(result, with_context=args.show_context), indent=2))
    elif result.answer.failed:
        print(f"Could not produce a valid answer: {result.answer.error}")
    else:
        print(format_answer(result.answer, result.mode))


class _LivePrinter:
    """Types the claim texts to the terminal as the streamed JSON reveals them (not yet checked)."""

    def __init__(self) -> None:
        self.text = ""
        self.claim = 0  # index of the claim being typed
        self.shown = 0  # characters of that claim already printed

    def add(self, piece: str) -> None:
        self.text += piece
        claims = progress(self.text).claims
        while self.claim < len(claims):
            current = claims[self.claim]
            if self.shown == 0:
                print(f"  {self.claim + 1}. ", end="")
            print(current.text[self.shown :], end="", flush=True)
            self.shown = len(current.text)
            if current.in_progress:
                return
            print()
            self.claim, self.shown = self.claim + 1, 0

    def finish(self) -> None:
        if self.shown:  # a claim was cut off mid-line
            print()
        print()


def _run(args: argparse.Namespace) -> AskResult:
    live = _LivePrinter() if args.stream and not args.json else None
    result: AskResult | None = None
    for kind, payload in run_ask_stream(
        args.case,
        mode=args.mode,
        k=args.top_k,
        scope=args.scope,
        model=args.model,
        expand=False if args.no_expand else None,
        synonyms=False if args.no_synonyms else None,
    ):
        if kind == "retrieved" and not args.json:  # printed before the slow LLM call
            print(f"{BANNER}\n\n{format_sources(payload.hits)}\n")
            reading = format_reading(payload.query)
            if reading:
                print(f"{reading}\n")
            if args.show_context:
                context = build_context(payload.hits)
                print(f"--- context sent to the model ---\n{context}\n---\n")
            if live:
                print("Drafting (not yet checked against the sources):")
        elif kind == "delta" and live:
            live.add(payload)
        elif kind == "retry" and live:
            print("\n  (the reply was not valid JSON; asking once more)")
        elif kind == "done":
            result = payload
    if live:
        live.finish()
    assert result is not None  # run_ask_stream always ends with 'done'
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except AskError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not result.hits:
        print(result.warnings[0])
        return 0
    _print_result(result, args)
    return 1 if result.answer.failed else 0


if __name__ == "__main__":
    sys.exit(main())
