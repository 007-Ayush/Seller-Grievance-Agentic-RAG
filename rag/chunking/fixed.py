"""Fixed-size chunks: the deliberately naive baseline for Version A (basic RAG).

Each document's text is flattened (structure, headings and clause numbers are ignored) and cut
into windows of about 300 approximate tokens with 50 tokens of overlap. The chunks reuse the
`Chunk` model with `kind='text'`, an empty `section_path`, the flag `fixed` and ids prefixed
`fx:`. Page numbers are not tracked (0). They are cached per document under
`data/cache/chunks_fixed/`; the file name carries a hash of everything the chunks depend on.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from rag.chunking.build import parse_hash
from rag.chunking.config import ChunkConfig
from rag.chunking.corpus import meta_from_entry, passing_documents
from rag.chunking.models import Chunk, DocMeta
from rag.chunking.text import approx_tokens, content_hash, words_for_tokens
from rag.parsing.models import ParsedDocument

WINDOW_TOKENS = 300
OVERLAP_TOKENS = 50
FIXED_FLAG = "fixed"
ID_PREFIX = "fx:"
CACHE_DIRNAME = "chunks_fixed"
CACHE_SCHEMA = 1  # bump when the chunk shape or the windowing rules change
_HASH_CHARS = 8


def plain_text(doc: ParsedDocument) -> str:
    """The document's block texts in reading order, headings and tables flattened to text."""
    return "\n".join(block.text for block in doc.blocks if block.text.strip())


def _windows(words: list[str], window_tokens: int, overlap_tokens: int) -> list[str]:
    size = words_for_tokens(window_tokens)
    step = max(1, size - words_for_tokens(overlap_tokens))
    pieces: list[str] = []
    start = 0
    while words:
        pieces.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += step
    return pieces


def chunk_fixed(
    parsed: ParsedDocument,
    meta: DocMeta,
    window_tokens: int = WINDOW_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[Chunk]:
    """Deterministic fixed windows over one document (same input, same ids, same text)."""
    if not 0 <= overlap_tokens < window_tokens:
        raise ValueError("overlap_tokens must be at least 0 and below window_tokens")
    pieces = _windows(plain_text(parsed).split(), window_tokens, overlap_tokens)
    chunks: list[Chunk] = []
    for ordinal, text in enumerate(pieces):
        digest = content_hash(text)
        chunks.append(
            Chunk(
                chunk_id=f"{ID_PREFIX}{meta.doc_id}:{ordinal:04d}:{digest[:_HASH_CHARS]}",
                doc_id=meta.doc_id,
                doc_title=meta.title,
                doc_type=meta.doc_type,
                scope=meta.scope,
                source_url=meta.source_url,
                version=meta.version,
                last_updated=meta.last_updated,
                effective_date=meta.effective_date,
                section_path=[],
                clause_ref=None,
                parent_id=f"{ID_PREFIX}{meta.doc_id}",
                page_start=0,
                page_end=0,
                kind="text",
                text=text,
                embed_text=text,
                token_count=approx_tokens(text),
                content_hash=digest,
                part=ordinal + 1,
                parts=len(pieces),
                flags=[FIXED_FLAG],
            )
        )
    return chunks


def _cache_path(chunks_dir: Path, parsed: ParsedDocument, meta: DocMeta) -> Path:
    key = [CACHE_SCHEMA, parse_hash(parsed), meta.to_dict(), WINDOW_TOKENS, OVERLAP_TOKENS]
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
    return chunks_dir / f"{meta.doc_id}.{digest[:_HASH_CHARS]}.jsonl"


def _read(path: Path) -> list[Chunk] | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [Chunk.from_dict(json.loads(line)) for line in lines if line.strip()]
    except (OSError, ValueError, TypeError):
        return None


def _write(path: Path, doc_id: str, chunks: list[Chunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    body = "".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in chunks)
    temporary.write_text(body, encoding="utf-8")
    os.replace(temporary, path)
    stale = re.compile(rf"{re.escape(doc_id)}\.[0-9a-f]{{{_HASH_CHARS}}}\.jsonl")
    for other in path.parent.iterdir():
        if other != path and stale.fullmatch(other.name):
            other.unlink()


def chunk_fixed_cached(
    parsed: ParsedDocument, meta: DocMeta, chunks_dir: Path, *, force: bool = False
) -> list[Chunk]:
    """`chunk_fixed`, served from the cache when the document and settings are unchanged."""
    path = _cache_path(chunks_dir, parsed, meta)
    if not force and path.is_file() and (cached := _read(path)) is not None:
        return cached
    chunks = chunk_fixed(parsed, meta)
    _write(path, meta.doc_id, chunks)
    return chunks


def chunk_corpus_fixed(
    config: ChunkConfig | None = None, *, scope: str | None = None, force: bool = False
) -> list[Chunk]:
    """Fixed-size chunks of every document the clause-aware chunker also accepts."""
    config = config or ChunkConfig()
    chunks_dir = config.paths.cache / CACHE_DIRNAME
    passing, _ = passing_documents(config, scope)
    chunks: list[Chunk] = []
    for entry, doc in sorted(passing, key=lambda pair: pair[0].doc_id):
        chunks += chunk_fixed_cached(doc, meta_from_entry(entry), chunks_dir, force=force)
    return chunks
