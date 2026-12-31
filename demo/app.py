"""Seller Grievance Assistant: Streamlit demo UI v0. Run: `uv run streamlit run demo/app.py`.

Heavy objects (embedding model, BM25 index, LLM cache) live in `st.cache_resource`, so a script
re-run never opens them again. Embedded Qdrant allows one client per folder and may be tied to
the thread that opened it (every script run is a new thread), so retrieval runs under a lock and
the pipeline closes the Qdrant client right after it; the next run reopens it lazily, never
alongside another one. The lock is released before the model starts writing.

An answer streams in: the sources appear as soon as retrieval ends, then the claim texts as the
model writes them, then the final cards (citations, quotes, flags) once the reply is checked.
"""

import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run demo/app.py` only puts demo/ on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from demo.components import (  # noqa: E402
    EXPAND_LABELS,
    MODE_LABELS,
    inject_css,
    live_html,
    render_confidence_placeholder,
    render_result,
    sources_html,
)
from demo.examples import example_choices, example_label  # noqa: E402
from rag.constants import DEFAULT_K, DOC_SCOPES  # noqa: E402
from rag.generation.partial import progress  # noqa: E402
from rag.pipeline import (  # noqa: E402
    BANNER,
    AskError,
    AskResources,
    AskResult,
    open_resources,
    run_ask_stream,
)
from rag.settings import get_settings  # noqa: E402

PLACEHOLDER = "Describe the situation in plain words, for example what happened and what you want."
ERROR_HINT = (
    "Is Ollama running (`ollama serve`) with the model pulled, and is the index built "
    "(`uv run python -m rag.ingest`, with the UI stopped)? Restart the UI after re-ingesting."
)
REDRAW_EVERY_S = 0.09  # live answer refresh interval; never redraw on every token
GENERATING = "Generating... verifying quotes at the end"
RETRYING = "The reply was not valid JSON; asking the model once more (this one is not streamed)..."


@st.cache_resource(show_spinner="Loading the embedding model and the index...")
def load_resources() -> AskResources:
    return open_resources(get_settings())


@st.cache_resource
def run_lock() -> threading.Lock:
    return threading.Lock()


@dataclass
class Options:
    """What the sidebar chose."""

    ks: dict[str, int]  # {mode: chunks} for each mode to run
    scope: str
    show_chunks: bool
    expand: str  # step expansion for hybrid: 'procedural', 'always' or 'off'
    synonyms: bool  # policy synonyms added to the search (hybrid only)
    gate: bool  # abstain without calling the model when the evidence is weak (hybrid only)
    rerank: bool  # re-order the hybrid candidates with the cross-encoder
    floor: bool  # block unrelated questions: no sources, no model call (basic and hybrid)


@dataclass
class Slot:
    """Two placeholders for one mode: the sources list and the answer area."""

    sources: Any
    live: Any


def locked_while_retrieving(events: Iterator[tuple[str, Any]]) -> Iterator[tuple[str, Any]]:
    """Hold the run lock for the first event only: retrieval (and the Qdrant client) is over by
    then, and generation, which takes the time, must not block other sessions.
    """
    with run_lock():
        first = next(events)
    yield first
    yield from events


def stream_one(slot: Slot, case: str, mode: str, k: int, options: Options) -> AskResult:
    """Run one mode, drawing into `slot`; returns the final result (AskError propagates)."""
    slot.live.caption("Retrieving sources...")
    events = run_ask_stream(
        case,
        mode=mode,
        k=k,
        scope=options.scope,
        settings=get_settings().model_copy(
            update={"rerank_enabled": options.rerank, "retrieval_floor_enabled": options.floor}
        ),
        resources=load_resources(),
        expand=options.expand,
        synonyms=options.synonyms,
        gate=options.gate,
    )
    reply, note, last_draw = "", GENERATING, 0.0
    for kind, payload in locked_while_retrieving(events):
        if kind == "blocked":  # unrelated question: the 'done' event draws the explanation
            slot.live.caption("No relevant sources found.")
        elif kind == "retrieved":
            sources = sources_html(
                payload.hits, payload.query.interpretations, payload.expansion_note
            )
            slot.sources.markdown(sources, unsafe_allow_html=True)
            slot.live.markdown(live_html(progress(""), note), unsafe_allow_html=True)
        elif kind in ("delta", "retry"):
            if kind == "delta":
                reply += payload
            else:
                note = RETRYING
            if kind == "retry" or time.monotonic() - last_draw >= REDRAW_EVERY_S:
                last_draw = time.monotonic()
                html = live_html(progress(reply), note)
                slot.live.markdown(html, unsafe_allow_html=True)
        else:  # done
            slot.sources.empty()  # the final view lists the retrieved chunks itself
            with slot.live.container():
                render_result(payload, show_chunks=options.show_chunks)
            return payload
    raise AssertionError("run_ask_stream always ends with 'done'")


def stream_answers(area: Any, case: str, options: Options) -> None:
    """Run the selected modes one after the other, each in its own column, inside `area`."""
    ks = options.ks
    results: list[AskResult] = []
    error = None
    with area.container():
        st.caption(f"Answer for: {case[:200]}")
        slots = []
        for position, (column, mode) in enumerate(zip(st.columns(len(ks)), ks, strict=True)):
            with column:
                if len(ks) > 1:
                    st.subheader(MODE_LABELS[mode])
                slots.append(Slot(sources=st.empty(), live=st.empty()))
            if position:
                slots[position].live.caption("Waiting...")
        for slot, (mode, k) in zip(slots, ks.items(), strict=True):
            try:
                results.append(stream_one(slot, case, mode, k, options))
            except AskError as exc:  # the sources stay on screen; later modes are skipped
                error = str(exc)
                with slot.live.container():
                    st.error(error)
                    st.caption(ERROR_HINT)
                for skipped in slots[len(results) + 1 :]:
                    skipped.live.caption("Skipped.")
                break
    st.session_state["last"] = {"case": case, "results": results, "error": error}


def use_example() -> None:
    if st.session_state["example"]:
        st.session_state["case"] = st.session_state["example"]


def sidebar() -> Options:
    """Draw the sidebar and return what the user chose."""
    settings = get_settings()
    side = st.sidebar
    side.header("Settings")
    mode = side.radio("Mode", list(MODE_LABELS), index=1, format_func=MODE_LABELS.get)
    side.button("Agentic (Version C) - coming in Step 5", disabled=True)
    compare = side.checkbox("Compare basic vs hybrid side by side")
    scope = side.selectbox("Scope", list(DOC_SCOPES))
    side.caption("Real and synthetic documents are never mixed in one search.")
    modes = list(MODE_LABELS) if compare else [mode]
    label = "Chunks k ({})" if compare else "Chunks (k)"
    ks = {
        m: side.slider(label.format(m), 3, 12, DEFAULT_K[m], key=f"k_{m}") for m in modes
    }
    show_chunks = side.checkbox("Show retrieved chunks", value=True)
    current = settings.expand_mode if settings.expand_siblings else "off"
    expand = side.selectbox(
        "Step expansion",
        list(EXPAND_LABELS),
        index=list(EXPAND_LABELS).index(current),
        format_func=EXPAND_LABELS.get,
        help=(
            "Hybrid only: when a numbered step is found, add the whole procedure (intro and "
            "steps). 'Procedural' does it only for how-to questions."
        ),
    )
    synonyms = side.checkbox(
        "Expand policy synonyms",
        value=settings.query_synonyms,
        help="Hybrid only: add the policy's own terms for the seller's wording to the search.",
    )
    rerank = side.checkbox(
        "Rerank with cross-encoder",
        value=settings.rerank_enabled,
        help=(
            "Hybrid only: a local cross-encoder re-orders the top candidates and sharpens the "
            "abstain gate. Falls back to the plain order if its model is not available."
        ),
    )
    floor = side.checkbox(
        "Block unrelated questions",
        value=settings.retrieval_floor_enabled,
        help=(
            "Basic and hybrid: when the question is clearly unrelated to every document (the best "
            "similarity is below a calibrated floor), retrieve nothing, show no sources and do "
            "not call the model. Separate from the weak-evidence check below."
        ),
    )
    gate = side.checkbox(
        "Abstain when evidence is weak",
        value=settings.gate_enabled,
        help=(
            "Hybrid only: when the retrieved sources barely match the question, do not call the "
            "model and show the closest documents instead. Can also silence a valid question."
        ),
    )
    side.selectbox(
        "Example questions",
        [""] + example_choices(),
        key="example",
        format_func=example_label,
        on_change=use_example,
    )
    side.divider()
    side.caption(f"Model: `{settings.llm_model_main}`")
    side.caption(f"Prompt version: `{settings.prompt_version}`")
    side.caption("More in `docs/demo.md` and `docs/ask.md`.")
    return Options(ks, scope, show_chunks, expand, synonyms, gate, rerank, floor)


def show_last(show_chunks: bool) -> None:
    last = st.session_state.get("last")
    if not last:
        return
    results: list[AskResult] = last["results"]
    if results:
        st.caption(f"Answer for: {last['case'][:200]}")
        for column, result in zip(st.columns(len(results)), results, strict=True):
            with column:
                if len(results) > 1:
                    st.subheader(MODE_LABELS[result.mode])
                render_result(result, show_chunks=show_chunks)
    if last["error"]:
        st.error(last["error"])
        st.caption(ERROR_HINT)


def main() -> None:
    st.set_page_config(page_title="Seller Grievance Assistant", layout="wide")
    inject_css()
    options = sidebar()

    st.title("Seller Grievance Assistant")
    st.caption(BANNER)
    st.info(
        "Runs fully locally. Excerpts come from the local corpus; do not share screenshots of "
        "real-corpus answers publicly."
    )
    case = st.text_area("The seller's situation", key="case", height=140, placeholder=PLACEHOLDER)
    asked = st.button("Ask", type="primary", disabled=not case.strip())
    area = st.empty()  # everything below the button; creating it wipes the previous answer
    if asked:
        st.session_state.pop("last", None)
        stream_answers(area, case.strip(), options)
    else:
        with area.container():
            show_last(options.show_chunks)
    render_confidence_placeholder()


main()
