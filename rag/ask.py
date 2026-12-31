"""`python -m rag.ask "case text"`: retrieve policy chunks, then a cited answer from a local LLM.

Two retrieval modes: `basic` (fixed-size chunks, dense top-5) and `hybrid` (clause-aware chunks,
BM25 + dense + RRF, top-8). Decision support only: the answer must be checked against its sources.
The work happens in `rag.pipeline.run_ask`; this module only parses arguments and prints.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from rag.agents.cli import run_agentic_cli
from rag.agents.constants import AGENTIC
from rag.cli_common import (
    add_expand_flags,
    add_floor_flag,
    add_gate_flag,
    add_rerank_flag,
    add_sufficiency_flag,
    error_exit,
    expand_override,
    settings_for,
)
from rag.constants import DOC_SCOPES, HYBRID, MODES, REAL, SCOPES
from rag.floor import FLOOR_HINT, FLOOR_NOTE, FLOOR_TITLE
from rag.gate import NOT_COVERED_NOTE, GateDecision, closest_titles, describe_signals
from rag.generation.answer import Answer, build_context
from rag.generation.partial import progress
from rag.messages import (
    ABSTAINED,
    CLOSEST_LOW_CONFIDENCE,
    MISSING_INFO_TITLE,
    NOT_COVERED_TITLE,
    SOURCES_DO_NOT_ANSWER,
    VERDICT_QUESTION,
)
from rag.pipeline import (
    BANNER,
    AskError,
    AskResult,
    result_payload,
    run_ask_stream,
)
from rag.retrieval.query import NormalizedQuery
from rag.retrieval.search import Hit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.ask", description=__doc__)
    parser.add_argument("case", help="the seller's case, in plain words")
    parser.add_argument("--mode", choices=(*MODES, AGENTIC), default=HYBRID)
    parser.add_argument("-k", "--top-k", type=int, default=None, help="chunks to retrieve")
    parser.add_argument("--scope", choices=SCOPES, default=REAL)
    parser.add_argument("--model", default=None, help="LLM for this run (default LLM_MODEL_MAIN)")
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="system prompt file in rag/generation/prompts (default PROMPT_VERSION)",
    )
    parser.add_argument("--show-context", action="store_true", help="print what the LLM sees")
    parser.add_argument("--json", action="store_true", help="print one JSON object instead")
    parser.add_argument(
        "--stream", action="store_true", help="show the claims as the model writes them"
    )
    add_expand_flags(parser)
    add_gate_flag(parser)
    add_rerank_flag(parser)
    add_floor_flag(parser)
    add_sufficiency_flag(parser)
    parser.add_argument(
        "--no-synonyms", action="store_true", help="hybrid: do not add policy terms to the search"
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="agentic only: also write the trace as a JSONL file and print its path",
    )
    return parser


def format_sources(hits: Sequence[Hit], expansion_note: str | None = None) -> str:
    expanded = sum(hit.expanded for hit in hits)
    extra = f" ({expanded} expanded steps)" if expanded else ""
    lines = [f"Retrieved {len(hits)} chunks{extra}:"]
    for number, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        where = " > ".join([chunk.doc_title, *chunk.section_path])
        label = "  (expanded step)" if hit.expanded else ""
        if hit.rerank_score is not None:
            label += f"  [rerank {hit.rerank_score:.2f} | fused {hit.score:.4f}]"
        lines.append(f"  C{number}  {where}{label}")
    if expansion_note:
        lines.append(expansion_note)
    return "\n".join(lines)


def format_reading(query: NormalizedQuery) -> str:
    """'Interpreted as' and 'Search terms added' lines; empty when the query was not changed."""
    lines = []
    if query.interpretations:
        lines.append("Interpreted as: " + "; ".join(query.interpretations))
    if query.added_terms:
        lines.append("Search terms added: " + " ".join(query.added_terms))
    return "\n".join(lines)


def format_abstained(gate: GateDecision, hits: Sequence[Hit]) -> str:
    """The banner for a question the confidence gate refused (no LLM was called)."""
    lines = [f"{ABSTAINED}: {gate.reason}"]
    if gate.signals:
        lines.append(f"Evidence: {describe_signals(gate.signals)}")
    lines += [NOT_COVERED_NOTE, "", f"{CLOSEST_LOW_CONFIDENCE}:"]
    lines += [f"  - {title}" for title in closest_titles(hits)]
    return "\n".join(lines)


def format_floor_blocked(reason: str) -> str:
    """The banner for an unrelated question: no sources, no model call (the relevance floor)."""
    return f"{FLOOR_TITLE}: {reason}\n{FLOOR_NOTE}\n{FLOOR_HINT}"


def _bullets(items: list[str]) -> list[str]:
    return [f"  - {item}" for item in items] or ["  (none)"]


def format_model_abstained(answer: Answer, hits: Sequence[Hit], mode: str) -> str:
    """The banner for an answer the model itself refused: its sources do not answer the question."""
    lines = [f"{ABSTAINED}: {SOURCES_DO_NOT_ANSWER}"]
    if answer.sufficiency_reason:
        lines.append(f"Reason (the model's own words): {answer.sufficiency_reason}")
    lines += ["", NOT_COVERED_TITLE, *_bullets(answer.not_covered)]
    lines += ["", "Closest documents (titles only):"]
    lines += [f"  - {title}" for title in closest_titles(hits)]
    lines += ["", _footer(answer, mode)]
    return "\n".join(lines)


def _footer(answer: Answer, mode: str) -> str:
    tokens = f"{answer.prompt_tokens} in / {answer.completion_tokens} out"
    cache = "hit" if answer.cached else "miss"
    verified = f"{answer.claims_supported}/{answer.claims_total}"
    return (
        f"mode {mode} | model {answer.model} | tokens {tokens} | "
        f"{answer.latency_s:.1f}s | cache {cache} | claims verified {verified}"
    )


def format_answer(answer: Answer, mode: str) -> str:
    """The claims with their citations and quotes, gaps, and a one-line footer."""
    numbers = answer.source_numbers()
    lines = []
    if answer.sufficiency:
        reason = f": {answer.sufficiency_reason}" if answer.sufficiency_reason else ""
        applied = " (not applied, claims kept)" if answer.sufficiency == "no" else ""
        lines.append(f"{VERDICT_QUESTION} {answer.sufficiency}{reason}{applied}\n")
    lines.append("Answer")
    for position, claim in enumerate(answer.claims, start=1):
        lines.append(f"{position}. {claim.text}")
        for citation in claim.citations:
            lines.append(f"   [{numbers[citation.chunk_id]}] {citation.describe()}")
        if claim.quote:
            lines.append(f'   quote: "{claim.quote}"')
        if claim.problem:
            lines.append(f"   ! {claim.problem}")
        if claim.warning:
            lines.append(f"   ! {claim.warning}")
        if note := claim.correction_note(numbers):
            lines.append(f"   ({note})")
    if not answer.claims:
        lines.append("  (none)")
    lines += ["", NOT_COVERED_TITLE, *_bullets(answer.not_covered)]
    lines += ["", MISSING_INFO_TITLE, *_bullets(answer.missing_info)]
    if answer.suppressed_claims:
        lines.append(f"({answer.suppressed_claims} claims dropped: the model said 'no')")
    lines += ["", _footer(answer, mode)]
    return "\n".join(lines)


def _print_result(result: AskResult, args: argparse.Namespace) -> None:
    if args.json:
        print(json.dumps(result_payload(result, with_context=args.show_context), indent=2))
    elif result.gated:
        print(f"mode {result.mode} | gated: no LLM call, retrieval only")
    elif result.answer.failed:
        print(f"Could not produce a valid answer: {result.answer.error}")
    elif result.abstained_by_model:
        print(format_model_abstained(result.answer, result.hits, result.mode))
    else:
        print(format_answer(result.answer, result.mode))


class _LivePrinter:
    """Types the claim texts to the terminal as the streamed JSON reveals them (not yet checked)."""

    def __init__(self) -> None:
        self.text = ""
        self.claim = 0  # index of the claim being typed
        self.shown = 0  # characters of that claim already printed
        self.verdict_shown = False

    def add(self, piece: str) -> None:
        self.text += piece
        seen = progress(self.text)
        if seen.verdict and not self.verdict_shown:  # the model's verdict comes before any claim
            self.verdict_shown = True
            print(f"  {VERDICT_QUESTION} {seen.verdict}")
        claims = seen.claims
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
        settings=settings_for(args),
        expand=expand_override(args),
        prompt_version=args.prompt_version,
        synonyms=False if args.no_synonyms else None,
        gate=False if args.no_gate else None,
    ):
        if kind == "blocked" and not args.json:
            print(f"{BANNER}\n\n{format_floor_blocked(payload)}\n")
        if kind == "retrieved" and not args.json:
            for note in payload.warnings:
                print(f"warning: {note}", file=sys.stderr)
        if kind == "retrieved" and not args.json and payload.gate and payload.gate.abstain:
            print(f"{BANNER}\n\n{format_abstained(payload.gate, payload.hits)}\n")
        elif kind == "retrieved" and not args.json:  # printed before the slow LLM call
            print(f"{BANNER}\n\n{format_sources(payload.hits, payload.expansion_note)}\n")
            if payload.signals:
                print(f"Evidence: {describe_signals(payload.signals)}\n")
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
    parser = _parser()
    args = parser.parse_args(argv)
    if args.mode == AGENTIC:
        if args.scope not in DOC_SCOPES:
            parser.error(f"--mode {AGENTIC} needs --scope {' or '.join(DOC_SCOPES)}")
        return run_agentic_cli(
            args.case, scope=args.scope, settings=settings_for(args), write=args.trace
        )
    if args.trace:
        parser.error(f"--trace only works with --mode {AGENTIC}")
    try:
        result = _run(args)
    except AskError as exc:
        return error_exit(exc)
    if result.floor_blocked:  # the banner was printed while running; --json prints the object
        if args.json:
            _print_result(result, args)
        return 0
    if not result.hits:
        print(result.warnings[0])
        return 0
    _print_result(result, args)
    return 1 if result.answer.failed else 0


if __name__ == "__main__":
    sys.exit(main())
