"""Anomaly checks on finished chunks: things that should be looked at before embedding.

Errors fail `python -m rag.chunking anomalies` (exit 1); warnings are for review. Only ids,
codes and counts are reported, never chunk text.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from rag.chunking.config import ChunkConfig
from rag.chunking.models import Chunk, ChunkedDocument
from rag.chunking.render import NO_HEADERS
from rag.chunking.units import FAQ_NO_ANSWER

ERROR = "error"
WARN = "warn"

# Chunk flags raised while chunking -> (anomaly code, level).
_FLAGS = {
    NO_HEADERS: ("table-row-no-headers", ERROR),
    FAQ_NO_ANSWER: ("faq-no-answer", WARN),
}


@dataclass(frozen=True)
class Anomaly:
    doc_id: str
    chunk_id: str
    code: str
    level: str  # 'error' | 'warn'
    message: str


def _check_chunk(chunk: Chunk, document: ChunkedDocument, config: ChunkConfig) -> list[Anomaly]:
    def found(code: str, level: str, message: str) -> Anomaly:
        return Anomaly(chunk.doc_id, chunk.chunk_id, code, level, message)

    out: list[Anomaly] = []
    if not chunk.text.strip():
        out.append(found("empty-text", ERROR, "chunk text is empty"))
    if chunk.token_count > config.max_tokens:
        # A table row is atomic: splitting it would orphan values from their headers.
        level = WARN if chunk.kind == "table_row" else ERROR
        out.append(found("over-max", level, f"{chunk.token_count} > {config.max_tokens} tokens"))
    if not chunk.section_path:
        out.append(found("no-section-path", ERROR, "chunk has no section path"))
    if chunk.parent_id not in document.parents:
        out.append(found("parent-missing", ERROR, f"parent {chunk.parent_id} not found"))
    for flag, (code, level) in _FLAGS.items():
        if flag in chunk.flags:
            out.append(found(code, level, f"chunk flagged {flag}"))
    return out


def find_anomalies(
    documents: Mapping[str, ChunkedDocument], config: ChunkConfig | None = None
) -> list[Anomaly]:
    """Every anomaly in `documents`, in document and chunk order."""
    config = config or ChunkConfig()
    counts = Counter(c.chunk_id for d in documents.values() for c in d.chunks)
    found: list[Anomaly] = []
    for document in documents.values():
        for chunk in document.chunks:
            found += _check_chunk(chunk, document, config)
            if counts[chunk.chunk_id] > 1:
                message = f"chunk_id occurs {counts[chunk.chunk_id]} times"
                found.append(Anomaly(chunk.doc_id, chunk.chunk_id, "duplicate-id", ERROR, message))
    return found


def errors(anomalies: list[Anomaly]) -> list[Anomaly]:
    return [a for a in anomalies if a.level == ERROR]
