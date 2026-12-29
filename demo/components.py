"""Rendering helpers for the demo: one result as status line, claim cards, gaps and sources.

Model and corpus text is always HTML-escaped before it goes into `st.markdown(...,
unsafe_allow_html=True)`. Generated HTML stays on one line per block because a blank line would end
a markdown HTML block. Nested `st.expander` is not allowed, so a chunk's text uses `<details>`.
"""

import html

import streamlit as st

from rag.generation.answer import Answer, Claim
from rag.generation.partial import StreamProgress
from rag.pipeline import AskResult, result_payload
from rag.retrieval.search import Hit

MODE_LABELS = {"basic": "Basic RAG (Version A)", "hybrid": "Hybrid RAG (Version B)"}

CSS = """
<style>
.sga-card{border:1px solid rgba(128,128,128,.35);border-left:4px solid #7c3aed;
 border-radius:10px;padding:.9rem 1.1rem;margin:0 0 1rem 0;background:rgba(124,58,237,.05)}
.sga-card-flagged{border-left-color:#d97706;background:rgba(217,119,6,.07)}
.sga-claim{font-size:1.02rem;margin-bottom:.5rem}
.sga-num{display:inline-block;min-width:1.6rem;height:1.6rem;line-height:1.6rem;text-align:center;
 border-radius:50%;background:#7c3aed;color:#fff;font-size:.8rem;margin-right:.6rem}
.sga-badge{display:inline-block;padding:0 .45rem;border-radius:6px;background:rgba(124,58,237,.18);
 font-weight:600;font-size:.82rem;margin-right:.3rem}
.sga-cite{font-size:.88rem;opacity:.85;margin:.2rem 0}
.sga-quote{margin:.6rem 0 .3rem;padding:.4rem .8rem;border-left:3px solid rgba(124,58,237,.6);
 background:rgba(128,128,128,.1);border-radius:0 6px 6px 0;font-style:italic}
.sga-flag{display:inline-block;margin-top:.4rem;padding:.1rem .6rem;border-radius:999px;
 background:rgba(217,119,6,.2);border:1px solid rgba(217,119,6,.7);font-size:.82rem;font-weight:600}
.sga-box{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:.8rem 1rem;height:100%}
.sga-box h4{margin:0 0 .4rem 0}
.sga-chunk{border:1px solid rgba(128,128,128,.3);border-radius:8px;padding:.4rem .8rem;margin:.4rem 0}
.sga-chunk summary{cursor:pointer;font-size:.9rem}
.sga-chunk-text{font-size:.85rem;margin-top:.5rem;opacity:.9}
.sga-pending{border:1px dashed rgba(128,128,128,.5);border-radius:10px;padding:.8rem 1rem;
 opacity:.55;margin-top:1rem}
.sga-live{border-left-color:rgba(124,58,237,.45)}
@keyframes sga-blink{50%{opacity:0}}
.sga-typing::after{content:"\\2588";margin-left:2px;opacity:.6;animation:sga-blink 1s steps(1) infinite}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _html(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


def _where(hit: Hit) -> str:
    return " > ".join([hit.chunk.doc_title, *hit.chunk.section_path])


def sources_html(hits: list[Hit], interpretations: list[str] | None = None) -> str:
    """The 'Sources found' list shown the moment retrieval finishes."""
    items = "".join(
        f"<li>{_html(_where(hit))}{' <i>(expanded step)</i>' if hit.expanded else ''}</li>"
        for hit in hits
    )
    read_as = ""
    if interpretations:
        read_as = f'<div class="sga-cite">Interpreted as: {_html("; ".join(interpretations))}</div>'
    return (
        f'{read_as}<div class="sga-box"><h4>Sources found ({len(hits)})</h4><ol>{items}</ol></div>'
    )


def live_html(drafting: StreamProgress, note: str) -> str:
    """The answer as it is being written: claim texts only, the newest one with a blinking caret.

    Citations and quotes are not shown yet: they are checked once the reply is complete.
    """
    cards = "".join(
        '<div class="sga-card sga-live"><div class="sga-claim'
        f'{" sga-typing" if claim.in_progress else ""}">'
        f'<span class="sga-num">{position}</span>{_html(claim.text)}</div></div>'
        for position, claim in enumerate(drafting.claims, start=1)
    )
    return f'<div class="sga-cite">{_html(note)}</div>{cards}'


def claim_card(position: int, claim: Claim, numbers: dict[str, int]) -> str:
    badges = "".join(
        f'<span class="sga-badge">[{numbers[citation.chunk_id]}]</span>'
        for citation in claim.citations
    )
    cites = "".join(
        f'<div class="sga-cite"><span class="sga-badge">[{numbers[citation.chunk_id]}]</span>'
        f"{_html(citation.describe())}</div>"
        for citation in claim.citations
    )
    quote = ""
    if claim.quote:
        quote = f'<div class="sga-quote">&ldquo;{_html(claim.quote)}&rdquo;</div>'
    flag = ""
    if claim.problem:
        flag = f'<div class="sga-flag">&#9888; {_html(claim.problem)}</div>'
    css = "sga-card sga-card-flagged" if claim.problem else "sga-card"
    return (
        f'<div class="{css}"><div class="sga-claim"><span class="sga-num">{position}</span>'
        f"{_html(claim.text)} {badges}</div>{cites}{quote}{flag}</div>"
    )


def _gap_box(title: str, items: list[str]) -> str:
    body = "".join(f"<li>{_html(item)}</li>" for item in items)
    inner = f"<ul>{body}</ul>" if items else "<i>None</i>"
    return f'<div class="sga-box"><h4>{title}</h4>{inner}</div>'


def chunk_html(number: int, hit: Hit, cited_as: int | None) -> str:
    chunk = hit.chunk
    where = _where(hit)
    if hit.expanded:  # not retrieved on its own: no rank or score to show
        tags = [f"C{number}", "expanded step", chunk.kind]
    else:
        tags = [f"C{number}", f"rank {hit.rank}", f"score {hit.score:.4f}", chunk.kind]
    tags.append(f"updated {chunk.last_updated or 'n/a'}")
    if chunk.boilerplate:
        tags.append("boilerplate")
    if cited_as:
        tags.append(f"cited as [{cited_as}]")
    summary = f"<b>{_html(where)}</b> &middot; {_html(' | '.join(tags))}"
    return (
        f'<details class="sga-chunk"><summary>{summary}</summary>'
        f'<div class="sga-chunk-text">{_html(chunk.text)}</div></details>'
    )


def status_line(result: AskResult) -> str:
    usage, answer = result.usage, result.answer
    cache = "cache hit" if usage.cached else "cache miss"
    return (
        f"**{MODE_LABELS[result.mode]}** · model `{result.model}` · {usage.latency_s:.1f} s · "
        f"{usage.prompt_tokens} in / {usage.completion_tokens} out tokens · "
        f"claims verified {answer.claims_supported}/{answer.claims_total} · {cache}"
    )


def _render_answer(answer: Answer, warnings: list[str]) -> None:
    if answer.failed:
        st.error(f"Could not produce a valid answer: {answer.error}")
    elif not answer.claims:
        for warning in warnings:
            st.warning(warning)
        st.info("No supported answer found in the sources; this case would go to a human.")
    numbers = answer.source_numbers()
    for position, claim in enumerate(answer.claims, start=1):
        st.markdown(claim_card(position, claim, numbers), unsafe_allow_html=True)


def render_result(result: AskResult, *, show_chunks: bool) -> None:
    answer = result.answer
    st.caption(status_line(result))
    if result.interpretations:
        st.info("Interpreted as: " + "; ".join(result.interpretations))
    st.markdown("#### Answer")
    _render_answer(answer, result.warnings)
    left, right = st.columns(2)
    left.markdown(_gap_box("Not covered", answer.not_covered), unsafe_allow_html=True)
    right.markdown(_gap_box("Missing information", answer.missing_info), unsafe_allow_html=True)
    if show_chunks and result.hits:
        numbers = answer.source_numbers()
        cited = {hit.chunk.chunk_id: numbers.get(hit.chunk.chunk_id) for hit in result.hits}
        title = f"Retrieved chunks ({len(result.hits)}"
        title += f", {result.expanded_count} expanded)" if result.expanded_count else ")"
        with st.expander(title):
            if result.added_terms:
                st.caption("Search terms added: " + " ".join(result.added_terms))
            st.markdown(
                "".join(
                    chunk_html(number, hit, cited[hit.chunk.chunk_id])
                    for number, hit in enumerate(result.hits, start=1)
                ),
                unsafe_allow_html=True,
            )
    with st.expander("Raw JSON"):
        st.json(result_payload(result, with_context=True), expanded=False)


def render_confidence_placeholder() -> None:
    st.markdown(
        '<div class="sga-pending"><b>Confidence and human review (Steps 5-6)</b><br>'
        "Per-stage confidence, the overall score and the &ldquo;needs human review&rdquo; "
        "banner will appear here once the agent and the gates exist.</div>",
        unsafe_allow_html=True,
    )
