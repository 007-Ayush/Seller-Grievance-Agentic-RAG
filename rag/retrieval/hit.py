"""The retrieval result type, in its own module so `siblings` and `search` can both use it."""

from dataclasses import dataclass

from rag.chunking.models import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based position in the returned list
    source: str  # 'dense' | 'bm25' | 'hybrid'
    expanded: bool = False  # added as a neighbour of a retrieved step, not retrieved itself
    expanded_from: str | None = None  # chunk_id of the retrieved step that pulled this one in
    in_procedure: bool = False  # part of a numbered-procedure block (intro + Step 1, 2, 3...)
    rerank_score: float | None = None  # cross-encoder logit (hybrid with the reranker on)
