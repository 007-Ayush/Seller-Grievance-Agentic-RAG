"""Chunking layer: parsed documents -> clause-aware, self-contained chunks.

One chunk per clause, FAQ pair or table row, with section paths, parent sections, deterministic
ids, boilerplate flags and a per-document JSONL cache. Standard library plus `rag.parsing` and
`rag.corpus` only. Run `python -m rag.chunking <build|stats|show|anomalies>`; see
docs/chunking.md.
"""

from rag.chunking.anomalies import Anomaly, find_anomalies
from rag.chunking.build import chunk_document
from rag.chunking.cache import load_chunks
from rag.chunking.config import ChunkConfig
from rag.chunking.corpus import CorpusChunking, chunk_corpus, chunk_corpus_report
from rag.chunking.models import Chunk, ChunkedDocument, DocMeta, ParentSection

__all__ = [
    "Anomaly",
    "Chunk",
    "ChunkConfig",
    "ChunkedDocument",
    "CorpusChunking",
    "DocMeta",
    "ParentSection",
    "chunk_corpus",
    "chunk_corpus_report",
    "chunk_document",
    "find_anomalies",
    "load_chunks",
]
