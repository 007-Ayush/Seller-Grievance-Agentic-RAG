"""Procedure blocks: when a numbered step is retrieved, bring the whole procedure along, in order.

Procedures ("Step 1 ... Step 2 ... Step 3 ...") are split into one chunk per step, and a search
for the whole procedure often finds only one of them. After ranking, each of the best few hits
whose section path ends in a numbered step heading anchors a PROCEDURE BLOCK: the section's intro
chunk, then every numbered step of that section in step order (several chunks of one step keep
document order). Steps that were not retrieved are added (within a budget); steps that were
retrieved on their own move into the block. The block sits where its best-ranked member was, or,
for how-to questions, at the very front of the context. Pure functions over chunks and hits: no
index, no embedding, no LLM.
"""

import re
from collections.abc import Sequence
from dataclasses import replace

from rag.chunking.models import Chunk
from rag.retrieval.hit import Hit

_STEP = re.compile(r"^step\s*(\d+)", re.IGNORECASE)  # "Step 3 - Submit", "STEP 3: ...", "Step3"

SiblingMap = dict[tuple[str, tuple[str, ...]], list[Chunk]]


def step_number(chunk: Chunk) -> int | None:
    """N when the chunk's section path ends with a heading starting `Step N`, else None."""
    if not chunk.section_path:
        return None
    match = _STEP.match(chunk.section_path[-1].strip())
    return int(match.group(1)) if match else None


def is_step(chunk: Chunk) -> bool:
    return step_number(chunk) is not None


def build_sibling_map(chunks: Sequence[Chunk]) -> SiblingMap:
    """(doc_id, parent path) -> the chunks that belong with a step of that parent, in order.

    Each list holds the numbered-step chunks directly under the parent path and the chunks
    whose own path is the parent (its intro). `chunks` must be in document order, as stored in
    the index. Boilerplate is left out: it is never worth the context. Chunks with no section
    path (a document's preamble) are never an intro.
    """
    siblings: SiblingMap = {}
    for chunk in chunks:
        path = tuple(chunk.section_path)
        if chunk.boilerplate or not path:
            continue
        siblings.setdefault((chunk.doc_id, path), []).append(chunk)  # intro of `path`
        if is_step(chunk):
            siblings.setdefault((chunk.doc_id, path[:-1]), []).append(chunk)
    return siblings


def _block_order(member: tuple[int, Hit]) -> tuple[int, int, int]:
    """Intro first, then steps by number; the document position breaks ties."""
    position, hit = member
    number = step_number(hit.chunk)
    return (0, 0, position) if number is None else (1, number, position)


def expand_siblings(
    hits: Sequence[Hit],
    siblings: SiblingMap,
    *,
    top_n: int,
    max_added: int,
    max_tokens: int,
    procedure_first: bool = False,
) -> list[Hit]:
    """`hits` with each retrieved numbered procedure gathered into one ordered block.

    Only the first `top_n` hits can anchor a block. For an anchor, the section's chunks (intro and
    numbered steps) not yet in `hits` are added in document order while at most `max_added`
    chunks and about `max_tokens` tokens in total are used; chunks already in `hits` are moved
    into the block instead (never duplicated). The block replaces its members at the position of
    its best-ranked member; with `procedure_first` the best-ranked block goes to the front.
    Added hits have score 0.0 and `expanded=True`; block members have `in_procedure=True`;
    ranks are renumbered 1..n.
    """
    found = {hit.chunk.chunk_id: hit for hit in hits}
    blocks: list[list[Hit]] = []  # in the rank order of their anchors
    block_of: dict[str, int] = {}
    added = tokens = 0
    for anchor in hits[:top_n]:
        anchor_id = anchor.chunk.chunk_id
        if not is_step(anchor.chunk) or anchor_id in block_of:
            continue
        parent = tuple(anchor.chunk.section_path[:-1])
        listed = siblings.get((anchor.chunk.doc_id, parent), [])
        if all(chunk.chunk_id != anchor_id for chunk in listed):
            continue  # not in the map (for example boilerplate): treated as a normal hit
        members: list[tuple[int, Hit]] = []
        for position, chunk in enumerate(listed):
            if chunk.chunk_id in block_of:
                continue
            if chunk.chunk_id in found:
                members.append((position, found[chunk.chunk_id]))
            elif added < max_added and tokens + chunk.token_count <= max_tokens:
                added += 1
                tokens += chunk.token_count
                new = Hit(chunk, 0.0, 0, anchor.source, expanded=True, expanded_from=anchor_id)
                members.append((position, new))
        block = [replace(hit, in_procedure=True) for _, hit in sorted(members, key=_block_order)]
        block_of.update({hit.chunk.chunk_id: len(blocks) for hit in block})
        blocks.append(block)

    out: list[Hit] = []
    placed: set[int] = set()
    if procedure_first and blocks:
        out.extend(blocks[0])
        placed.add(0)
    for hit in hits:
        index = block_of.get(hit.chunk.chunk_id)
        if index is None:
            out.append(hit)
        elif index not in placed:
            out.extend(blocks[index])
            placed.add(index)
    return [replace(hit, rank=rank) for rank, hit in enumerate(out, start=1)]
