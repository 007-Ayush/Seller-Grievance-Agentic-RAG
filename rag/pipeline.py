"""The ask pipeline: retrieve policy chunks, then a cited answer from a local LLM.

`run_ask` is the one blocking entry point shared by the CLI (`rag.ask`) and the Streamlit demo;
`run_ask_stream` is the same pipeline as a generator of progress events (sources, then the
answer as it is written). Without
`resources` it opens (and closes) everything per call, like a script. A long-lived caller (the
demo) opens `AskResources` once and passes them in, so embedded Qdrant is never opened twice.
Every expected failure (no index, Ollama down, model missing, bad option) becomes `AskError`
with a message that is safe to show to the user as is.
"""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from rag.embedding import EmbeddingUnavailable, get_embedding_provider
from rag.generation import LLMUnavailable, get_llm
from rag.generation.answer import Answer, answer_case_stream, build_context
from rag.retrieval.index import IndexProblem, load_index
from rag.retrieval.query import NormalizedQuery, is_procedural, query_for_mode
from rag.retrieval.search import Hit, SearchFilter, search
from rag.settings import RagSettings, get_settings

BANNER = "Decision support only. Check the cited sources."
DEFAULT_K = {"basic": 5, "hybrid": 8}
_FRIENDLY_ERRORS = (
    IndexProblem,
    EmbeddingUnavailable,
    LLMUnavailable,
    NotImplementedError,
    ValueError,
)


class AskError(RuntimeError):
    """A problem the user can act on; `str(error)` is the message to display."""


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


@dataclass
class AskResult:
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

    @property
    def interpretations(self) -> list[str]:
        """How the seller's wording was read (synonym-rule notes); empty when nothing applied."""
        return self.query.interpretations if self.query else []

    @property
    def added_terms(self) -> list[str]:
        return self.query.added_terms if self.query else []

    @property
    def expanded_count(self) -> int:
        """How many of the hits are neighbouring steps added by sibling expansion."""
        return sum(hit.expanded for hit in self.hits)


@dataclass(frozen=True)
class Retrieved:
    """The payload of the 'retrieved' event: what was found, and how the question was searched."""

    hits: list[Hit]
    query: NormalizedQuery

    @property
    def expanded_count(self) -> int:
        return sum(hit.expanded for hit in self.hits)


@dataclass
class AskResources:
    """What a run needs: the embedder, the loaded index (BM25 + Qdrant) and the cached LLM."""

    provider: Any
    index: Any
    llm: Any

    def close(self) -> None:
        for resource in (self.llm, self.index, self.provider):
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
    return AskResources(provider, index, llm)


def run_ask_stream(
    case_text: str,
    *,
    mode: str = "hybrid",
    k: int | None = None,
    scope: str = "real",
    model: str | None = None,
    settings: RagSettings | None = None,
    resources: AskResources | None = None,
    expand: bool | None = None,
    synonyms: bool | None = None,
) -> Iterator[tuple[str, Any]]:
    """Retrieve for `case_text` in `mode`, then answer it, reporting progress as it happens.

    `expand` (sibling steps) and `synonyms` (policy terms added to the search) default to the
    settings and only affect hybrid mode; basic is the unchanged baseline.

    Yields `(kind, payload)` pairs:
    - ('retrieved', Retrieved) right after retrieval (not sent when nothing was found);
    - ('delta', text) for each piece of the model's reply;
    - ('retry', None) when the reply was not valid JSON and is asked for once more;
    - ('done', AskResult) last, always.
    Embedded Qdrant is only needed for retrieval, so its client is closed before the LLM is
    called; a caller that shares it may hold a lock for the first event only.
    """
    if mode not in DEFAULT_K:
        raise AskError(f"unknown mode {mode!r}; use one of {', '.join(DEFAULT_K)}")
    settings = settings or get_settings()
    owned = resources is None
    opened: AskResources | None = None
    result: AskResult | None = None
    try:
        opened = resources or open_resources(settings)
        top_k = k or DEFAULT_K[mode]
        flt = SearchFilter(scope=scope)
        use_synonyms = settings.query_synonyms if synonyms is None else synonyms
        query = query_for_mode(case_text, mode, use_synonyms)
        procedural = is_procedural(case_text)
        try:
            hits = list(
                search(
                    opened.index,
                    opened.provider,
                    query.search_text,
                    settings,
                    mode=mode,
                    flt=flt,
                    top_k=top_k,
                    expand=expand,
                    procedure_first=procedural,
                )
            )
        finally:
            opened.index.close()  # reopened lazily by the next search
        model_name = model or settings.llm_model_main
        if not hits:
            note = f"No relevant sources found ({mode}, scope {scope}); no answer given."
            result = AskResult(
                mode, model_name, scope, top_k, [], Answer(), warnings=[note], query=query
            )
        else:
            yield ("retrieved", Retrieved(hits, query))
            answer = Answer()
            for kind, payload in answer_case_stream(
                case_text,
                hits,
                opened.llm,
                max_context_chunks=len(hits),  # top_k plus any expanded steps
                model=model_name,
                prompt_version=settings.prompt_version,
                interpretations=query.interpretations,
                ambiguous=query.ambiguous,
            ):
                if kind == "done":
                    answer = payload
                else:
                    yield (kind, payload)
            usage = Usage(
                answer.prompt_tokens, answer.completion_tokens, answer.latency_s, answer.cached
            )
            result = AskResult(
                mode,
                answer.model or model_name,
                scope,
                top_k,
                hits,
                answer,
                usage,
                query=query,
                procedure_first=procedural and any(hit.in_procedure for hit in hits),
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
    mode: str = "hybrid",
    k: int | None = None,
    scope: str = "real",
    model: str | None = None,
    settings: RagSettings | None = None,
    resources: AskResources | None = None,
    expand: bool | None = None,
    synonyms: bool | None = None,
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
        "sources": sources,
        "answer": asdict(result.answer) | result.answer.stats(),
        "usage": asdict(result.usage),
        "warnings": result.warnings,
    }
    if with_context:
        payload["context"] = build_context(result.hits)
    return payload
