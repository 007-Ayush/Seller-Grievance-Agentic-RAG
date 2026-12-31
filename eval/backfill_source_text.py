"""`python -m eval.backfill_source_text`: add `source_text` to older drafted cases (one-time).

Cases drafted before the text-overlap metric existed carry only a locator (document + section).
For each `llm_draft` row without `source_text`, in `eval/golden_local.jsonl` and
`eval/drafts.jsonl`, the source chunk is found in the index and its text stored in the row (these
files are local and gitignored; the text is real). A case is filled when

- it still names its `source_chunk_id` (a draft), or
- exactly one chunk matches its locator (document and section), or
- several match and one clearly shares the most words with the question.

Ties and missing matches are skipped and counted. Safe to run again. No LLM, nothing is asked.
"""

import sys
from dataclasses import replace

from eval.golden import DRAFTS_PATH, LOCAL_PATH, Case, load_cases, write_cases
from eval.metrics import matches, tokens
from eval.scoring import place_of
from rag.chunking.models import Chunk
from rag.constants import REAL
from rag.retrieval.index import IndexProblem, load_index
from rag.settings import get_settings

FILLED, ALREADY, AMBIGUOUS, NO_MATCH, NO_LOCATOR = (
    "filled",
    "already had it",
    "skipped (ambiguous)",
    "skipped (no matching chunk)",
    "skipped (no locator: out of scope)",
)


def find_chunk(case: Case, chunks: list[Chunk]) -> tuple[Chunk | None, str]:
    """(the source chunk or None, why)."""
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    if case.source_chunk_id in by_id:
        return by_id[case.source_chunk_id], FILLED
    if not case.expected_sections:
        return None, NO_LOCATOR
    found = [
        chunk
        for chunk in chunks
        if any(matches(locator, place_of(chunk)) for locator in case.expected_sections)
    ]
    if not found:
        return None, NO_MATCH
    if len(found) == 1:
        return found[0], FILLED
    words = tokens(case.question)
    scored = sorted(
        ((len(words & tokens(chunk.text)), chunk) for chunk in found),
        key=lambda pair: -pair[0],
    )
    return (None, AMBIGUOUS) if scored[0][0] == scored[1][0] else (scored[0][1], FILLED)


def backfill(cases: list[Case], chunks: list[Chunk]) -> tuple[list[Case], dict[str, int]]:
    """The cases with `source_text` filled in where possible, and a count per outcome."""
    counts: dict[str, int] = {}
    updated = []
    for case in cases:
        if case.source != "llm_draft":
            updated.append(case)
            continue
        if case.source_text:
            status = ALREADY
        else:
            chunk, status = find_chunk(case, chunks)
            if chunk is not None:
                case = replace(case, source_text=chunk.text)
        counts[status] = counts.get(status, 0) + 1
        updated.append(case)
    return updated, counts


def main() -> int:
    try:
        index = load_index(get_settings())
    except (IndexProblem, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        chunks = [chunk for chunk in index.chunks if chunk.scope == REAL]
        for path in (LOCAL_PATH, DRAFTS_PATH):
            cases = load_cases(path)
            if not cases:
                print(f"{path.name}: no cases")
                continue
            updated, counts = backfill(cases, chunks)
            if updated != cases:
                write_cases(path, updated)
            summary = ", ".join(f"{count} {status}" for status, count in counts.items())
            print(f"{path.name}: {summary or 'no llm_draft cases'}")
    finally:
        index.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
