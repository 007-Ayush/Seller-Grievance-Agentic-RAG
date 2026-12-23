"""Human-readable Markdown rendering of a `ParsedDocument` (for eyeballing parser output)."""

from rag.parsing.models import Block, ParsedDocument


def _render_block(block: Block) -> str:
    text = block.text
    if block.kind == "heading":
        return f"{'#' * min(block.meta.get('level', 2), 6)} {text}"
    if block.kind == "list_item":
        return f"{'  ' * (block.meta.get('level', 1) - 1)}- {text}"
    if block.kind == "callout":
        quoted = "\n".join(f"> {line}" for line in text.split("\n"))
        return f"> **{block.meta.get('label', 'Note')}**\n{quoted}"
    if block.kind == "table_row":
        return f"- `{block.meta.get('mode', '?')}` {text}"
    if block.kind == "faq_question":
        flag = "  _(no answer captured)_" if block.meta.get("empty_answer") else ""
        return f"**Q: {text}**{flag}"
    if block.kind == "faq_answer":
        return "\n".join(
            f"A: {line}" if i == 0 else line for i, line in enumerate(text.split("\n"))
        )
    return text


def _page_markers(blocks: list[Block]) -> list[int | None]:
    """For each block, the page number to announce before it (None = no marker).

    Markers only move forward and never land on a FAQ answer: an answer belongs to the
    question right above it, even when a page break fell between them (the exact pages
    stay on `Block.page_start` / `page_end`). The marker then appears before the next block.
    """
    shown = 0
    out: list[int | None] = []
    for block in blocks:
        announce = block.kind != "faq_answer" and block.page_start > shown
        out.append(block.page_start if announce else None)
        if announce:
            shown = block.page_start
    return out


def to_markdown(doc: ParsedDocument) -> str:
    out = [
        f"# {doc.title}",
        "",
        f"- doc_id: `{doc.doc_id}`  type: `{doc.doc_type}`  pages: {doc.page_count}",
        f"- last_updated: {doc.last_updated}  version: {doc.version_label}"
        f"  date_confirmed: {doc.date_confirmed}",
        f"- source: {doc.source_file}",
        "",
    ]
    for block, marker in zip(doc.blocks, _page_markers(doc.blocks), strict=True):
        if marker is not None:
            out += [f"<!-- page {marker} -->", ""]
        out += [_render_block(block), ""]
    if doc.warnings:
        out += ["## Parser warnings", ""] + [f"- {w}" for w in doc.warnings] + [""]
    if doc.infos:
        out += ["## Parser notes", ""] + [f"- {i}" for i in doc.infos] + [""]
    return "\n".join(out)
