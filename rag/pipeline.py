"""The ask pipeline: retrieve policy chunks, then a cited answer from a local LLM.

`run_ask` is the one blocking entry point shared by the CLI (`rag.ask`) and the Streamlit demo;
`run_ask_stream` is the same pipeline as a generator of progress events (sources, then the
answer as it is written). Without
`resources` it opens (and closes) everything per call, like a script. A long-lived caller (the
demo) opens `AskResources` once and passes them in, so embedded Qdrant is never opened twice.
Every expected failure (no index, Ollama down, model missing, bad option) becomes `AskError`
with a message that is safe to show to the user as is.
"""

from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any

from rag.constants import DEFAULT_K, HYBRID, MODES, REAL
from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.floor import FLOOR_NOTE, floor_for
from rag.gate import NOT_COVERED_NOTE, GateDecision, check
from rag.generation import LLMUnavailable, get_llm
from rag.generation.answer import Answer, answer_case_stream, build_context
from rag.retrieval.index import IndexProblem, load_index
from rag.retrieval.query import NormalizedQuery, is_procedural, query_for_mode
from rag.retrieval.rerank import get_reranker
from rag.retrieval.search import Hit, SearchFilter, expansion_plan, search_chunks
from rag.retrieval.signals import RetrievalSignals
from rag.settings import RagSettings, get_settings

BANNER = "Decision support only. Check the cited sources."
_FRIENDLY_ERRORS = (
    IndexProblem,
    EmbeddingUnavailable,
    LLMUnavailable,
    NotImplementedError,
    ValueError,
)


class AskError(RuntimeError):
    """A problem the user can act on; `str(error)` is the message to display."""


def validate_mode(mode: str) -> None:
    """Raise `AskError` unless `mode` is one of `rag.constants.MODES` (basic, hybrid)."""
    if mode not in MODES:
        raise AskError(f"unknown mode {mode!r}; use one of {', '.join(MODES)}")


def expansion_note(expansion: str) -> str | None:
    """Text for the UI and CLI when step expansion was skipped for a non-how-to question."""
    return "expansion: skipped (not a how-to question)" if expansion == "skipped" else None


class _ExpansionInfo:
    """`expansion_note` and `expanded_count` for a result that has `expansion` and `hits`."""

    expansion: str
    hits: list[Hit]

    @property
    def expansion_note(self) -> str | None:
        return expansion_note(self.expansion)

    @property
    def expanded_count(self) -> int:
        """How many of the hits are neighbouring steps added by sibling expansion."""
        return sum(hit.expanded for hit in self.hits)


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


@dataclass
class AskResult(_ExpansionInfo):
    mode: str
    model: str
    scope: str
    k: int
    hits: list[Hit]
    answer: Answer
    usage: Usage = field(default_factory=Usage)
    warnings: list[str] = field(default_factory=list)
    query: NormalizedQuery | None = None  # how the question was turned into a search text
    procedure_first: bool = False  # a numbered procedure was moved to the front of the context
    expansion: str = "off"  # hybrid step expansion: 'on', 'skipped' (not a how-to) or 'off'
    signals: RetrievalSignals | None = None  # hybrid only: the confidence signals
    gated: bool = False  # the confidence gate abstained: the LLM was not called
    gate_reason: str = ""  # e.g. 'weak evidence: dense 0.41 < 0.52'
    floor_blocked: bool = False  # the relevance floor fired: no hits, no sources, no LLM call
    floor_reason: str = ""  # e.g. 'unrelated: dense 0.41 < 0.55'
    # The model said 'no' (the sources do not answer the question) and SUFFICIENCY_ABSTAIN applied:
    # no claims; the hits stay (their titles are shown as the closest documents).
    abstained_by_model: bool = False

    @property
    def interpretations(self) -> list[str]:
        """How the seller's wording was read (synonym-rule notes); empty when nothing applied."""
        return self.query.interpretations if self.query else []

    @property
    def added_terms(self) -> list[str]:
        return self.query.added_terms if self.query else []


@dataclass(frozen=True)
class Retrieved(_ExpansionInfo):
    """The payload of the 'retrieved' event: what was found, and how the question was searched."""

    hits: list[Hit]
    query: NormalizedQuery
    expansion: str = "off"
    signals: RetrievalSignals | None = None  # hybrid only
    gate: GateDecision | None = None  # hybrid with the gate on: what it decided
    warnings: list[str] = field(default_factory=list)  # e.g. 'rerank unavailable: ...'


@dataclass
class AskResources:
    """What a run needs: the embedder, the loaded index (BM25 + Qdrant) and the cached LLM."""

    provider: Any
    index: Any
    llm: Any
    reranker: Any = None  # a `Reranker` (used by hybrid when RERANK_ENABLED)

    def close(self) -> None:
        for resource in (self.llm, self.index, self.provider, self.reranker):
            if resource is not None:
                resource.close()


def open_resources(settings: RagSettings) -> AskResources:
    provider = index = None
    try:
        provider = get_embedding_provider(settings)
        index = load_index(settings, expected_model=provider.model_name)
        llm = get_llm(settings)
    except _FRIENDLY_ERRORS as exc:
        for resource in (index, provider):
            if resource is not None:
                resource.close()
        raise AskError(str(exc)) from exc
    return AskResources(provider, index, llm, get_reranker(settings))


@dataclass(frozen=True)
class Retrieval:
    """What `retrieve` found and how: hits (ranked, then any expanded steps), the search query."""

    hits: list[Hit]
    query: NormalizedQuery
    expansion: str  # 'on', 'skipped' or 'off' (see `rag.retrieval.search.expansion_plan`)
    procedural: bool
    top_k: int
    signals: RetrievalSignals | None = None  # hybrid only
    warnings: list[str] = field(default_factory=list)
    floor_blocked: bool = False  # the relevance floor fired: `hits` is empty on purpose
    floor_reason: str = ""


def retrieve(
    case_text: str,
    resources: AskResources,
    settings: RagSettings,
    *,
    mode: str = HYBRID,
    k: int | None = None,
    scope: str = REAL,
    expand: str | None = None,
    synonyms: bool | None = None,
    doc_families: Collection[str] | None = None,
) -> Retrieval:
    """Retrieval alone, exactly as `run_ask_stream` does it (the eval harness reuses it).

    `doc_families` (default None: no restriction) searches only the given document families;
    it is what a routed agent run and the oracle experiment pass (see `SearchFilter`).

    The embedded Qdrant client is closed afterwards (reopened lazily by the next search).
    A question below the relevance floor of the mode (basic and hybrid, `rag.floor`) returns no
    hits and `floor_blocked=True`.
    """
    validate_mode(mode)
    top_k = k or DEFAULT_K[mode]
    use_synonyms = settings.query_synonyms if synonyms is None else synonyms
    query = query_for_mode(case_text, mode, use_synonyms)
    procedural = is_procedural(case_text)
    use_reranker = mode == HYBRID and settings.rerank_enabled and resources.reranker is not None
    try:
        expansion = expansion_plan(settings, expand, procedural) if mode == HYBRID else "off"
        found = search_chunks(
            resources.index,
            resources.provider,
            query.search_text,
            settings,
            mode=mode,
            flt=SearchFilter(scope=scope, doc_families=doc_families),
            top_k=top_k,
            expand=expand,
            procedural=procedural,
            question=case_text,
            reranker=resources.reranker if use_reranker else None,
            floor=floor_for(settings, mode),
        )
    except _FRIENDLY_ERRORS as exc:
        raise AskError(str(exc)) from exc
    finally:
        resources.index.close()
    if found.blocked:
        reason = str(found.blocked)
        return Retrieval([], query, "off", procedural, top_k, None, found.notes, True, reason)
    return Retrieval(found.hits, query, expansion, procedural, top_k, found.signals, found.notes)


def _ask_result(
    found: Retrieval, answer: Answer, *, mode: str, scope: str, model: str, **extra: Any
) -> AskResult:
    """An `AskResult` for a retrieval: the fields every path shares; `extra` adds or overrides."""
    shared: dict[str, Any] = {
        "hits": found.hits,
        "query": found.query,
        "expansion": found.expansion,
        "warnings": list(found.warnings),
    }
    return AskResult(
        mode=mode, model=model, scope=scope, k=found.top_k, answer=answer, **(shared | extra)
    )


def run_ask_stream(
    case_text: str,
    *,
    mode: str = HYBRID,
    k: int | None = None,
    scope: str = REAL,
    model: str | None = None,
    settings: RagSettings | None = None,
    resources: AskResources | None = None,
    expand: str | None = None,
    synonyms: bool | None = None,
    prompt_version: str | None = None,
    gate: bool | None = None,
) -> Iterator[tuple[str, Any]]:
    """Retrieve for `case_text` in `mode`, then answer it, reporting progress as it happens.

    `expand` ('procedural', 'always' or 'off') and `synonyms` (policy terms added to the search)
    default to the settings and only affect hybrid mode; basic is the unchanged baseline.
    `prompt_version` (default `settings.prompt_version`) picks the system prompt file.
    `gate` (default `settings.gate_enabled`; hybrid only) lets the confidence gate abstain on
    weak evidence: the LLM is then not called, and the result has `gated=True`.

    Yields `(kind, payload)` pairs:
    - ('blocked', reason) right after retrieval when the relevance floor fired: the question is
      unrelated to every document, so there are no sources and no model call (then 'done');
    - ('retrieved', Retrieved) right after retrieval (not sent when nothing was found);
    - ('delta', text) for each piece of the model's reply (none when the gate abstained);
    - ('retry', None) when the reply was not valid JSON and is asked for once more;
    - ('done', AskResult) last, always.
    Embedded Qdrant is only needed for retrieval, so its client is closed before the LLM is
    called; a caller that shares it may hold a lock for the first event only.
    """
    validate_mode(mode)
    settings = settings or get_settings()
    owned = resources is None
    opened: AskResources | None = None
    result: AskResult | None = None
    try:
        opened = resources or open_resources(settings)
        found = retrieve(
            case_text,
            opened,
            settings,
            mode=mode,
            k=k,
            scope=scope,
            expand=expand,
            synonyms=synonyms,
        )
        hits, query, expansion = found.hits, found.query, found.expansion
        procedural = found.procedural
        model_name = model or settings.llm_model_main
        build = partial(_ask_result, found, mode=mode, scope=scope)
        decision = check(found.signals, settings, mode=mode, enabled=gate) if hits else None
        if found.floor_blocked:
            yield ("blocked", found.floor_reason)
            result = build(
                Answer(not_covered=[FLOOR_NOTE], model=model_name),
                model=model_name,
                floor_blocked=True,
                floor_reason=found.floor_reason,
            )
        elif not hits:
            note = f"No relevant sources found ({mode}, scope {scope}); no answer given."
            result = build(Answer(), model=model_name, warnings=[note, *found.warnings])
        else:
            yield (
                "retrieved",
                Retrieved(hits, query, expansion, found.signals, decision, found.warnings),
            )
        if decision and decision.abstain:  # weak evidence: say so, and do not call the LLM
            result = build(
                Answer(not_covered=[NOT_COVERED_NOTE], model=model_name),
                model=model_name,
                signals=found.signals,
                gated=True,
                gate_reason=decision.reason,
            )
        elif hits:
            answer = Answer()
            for kind, payload in answer_case_stream(
                case_text,
                hits,
                opened.llm,
                max_context_chunks=len(hits),  # top_k plus any expanded steps
                model=model_name,
                prompt_version=prompt_version or settings.prompt_version,
                interpretations=query.interpretations,
                ambiguous=query.ambiguous,
                apply_sufficiency=settings.sufficiency_abstain,
            ):
                if kind == "done":
                    answer = payload
                else:
                    yield (kind, payload)
            usage = Usage(
                answer.prompt_tokens, answer.completion_tokens, answer.latency_s, answer.cached
            )
            result = build(
                answer,
                model=answer.model or model_name,
                usage=usage,
                procedure_first=procedural and any(hit.in_procedure for hit in hits),
                signals=found.signals,
                abstained_by_model=answer.sufficiency == "no" and settings.sufficiency_abstain,
            )
    except _FRIENDLY_ERRORS as exc:
        raise AskError(str(exc)) from exc
    finally:
        if owned and opened is not None:
            opened.close()
    yield ("done", result)


def run_ask(
    case_text: str,
    *,
    mode: str = HYBRID,
    k: int | None = None,
    scope: str = REAL,
    model: str | None = None,
    settings: RagSettings | None = None,
    resources: AskResources | None = None,
    expand: str | None = None,
    synonyms: bool | None = None,
    prompt_version: str | None = None,
    gate: bool | None = None,
) -> AskResult:
    """Retrieve for `case_text` in `mode`, then answer it: the last event of `run_ask_stream`."""
    result: AskResult | None = None
    for kind, payload in run_ask_stream(
        case_text,
        mode=mode,
        k=k,
        scope=scope,
        model=model,
        settings=settings,
        resources=resources,
        expand=expand,
        synonyms=synonyms,
        prompt_version=prompt_version,
        gate=gate,
    ):
        if kind == "done":
            result = payload
    assert result is not None  # run_ask_stream always ends with 'done'
    return result


def result_payload(result: AskResult, *, with_context: bool = False) -> dict[str, Any]:
    """A JSON-ready dict of the result (used by `--json` and the demo's raw view)."""
    sources = [
        {
            "label": f"C{number}",
            "chunk_id": hit.chunk.chunk_id,
            "doc_title": hit.chunk.doc_title,
            "section_path": hit.chunk.section_path,
            "score": hit.score,
            "rerank_score": hit.rerank_score,
            "expanded": hit.expanded,
        }
        for number, hit in enumerate(result.hits, start=1)
    ]
    payload: dict[str, Any] = {
        "disclaimer": BANNER,
        "mode": result.mode,
        "scope": result.scope,
        "model": result.model,
        "k": result.k,
        "interpretations": result.interpretations,
        "added_terms": result.added_terms,
        "expanded_count": result.expanded_count,
        "procedure_first": result.procedure_first,
        "expansion": result.expansion,
        "signals": result.signals.as_dict() if result.signals else None,
        "gated": result.gated,
        "gate_reason": result.gate_reason,
        "floor_blocked": result.floor_blocked,
        "floor_reason": result.floor_reason,
        "abstained_by_model": result.abstained_by_model,
        "sources": sources,
        "answer": asdict(result.answer) | result.answer.stats(),
        "usage": asdict(result.usage),
        "warnings": result.warnings,
    }
    if with_context:
        payload["context"] = build_context(result.hits)
    return payload
