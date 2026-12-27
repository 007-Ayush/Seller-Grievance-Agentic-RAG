"""The on-disk chunk cache: `<doc_id>.<parse_hash8>.jsonl` + `<doc_id>.<parse_hash8>.parents.json`.

The JSONL holds one chunk per line. The sibling holds the parent sections, the *cache key*
(parse output, chunk config, corpus metadata, boilerplate annotations) and a checksum of the
JSONL. A cached document is reused only when the stored key equals today's key and the JSONL
matches its checksum, so changing any input rebuilds it and a half-written pair is never
trusted. Output is deterministic: the same inputs produce byte-identical files.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rag.chunking.build import chunk_document, parse_hash
from rag.chunking.config import ChunkConfig
from rag.chunking.models import Chunk, ChunkedDocument, DocMeta, ParentSection
from rag.parsing.models import ParsedDocument

CACHE_SCHEMA = 1  # bump when the Chunk / ParentSection shape or the chunking rules change
CACHED = "cached"
BUILT = "built"
_HASH_CHARS = 8


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(payload: Any) -> str:
    return _sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False))


def cache_key(
    parsed: ParsedDocument,
    meta: DocMeta,
    config: ChunkConfig,
    boilerplate: Mapping[int, str],
) -> dict[str, Any]:
    """Everything the chunks depend on, as a small JSON-able dict."""
    return {
        "schema": CACHE_SCHEMA,
        "parse_hash": parse_hash(parsed),
        "config": config.fingerprint(),
        "meta": _digest(meta.to_dict()),
        "boilerplate": _digest(sorted(boilerplate.items())),
    }


def chunks_path(chunks_dir: Path, doc_id: str, parse_hash_hex: str) -> Path:
    return chunks_dir / f"{doc_id}.{parse_hash_hex[:_HASH_CHARS]}.jsonl"


def parents_path(chunks_dir: Path, doc_id: str, parse_hash_hex: str) -> Path:
    return chunks_dir / f"{doc_id}.{parse_hash_hex[:_HASH_CHARS]}.parents.json"


def _name_pattern(doc_id: str, suffix: str) -> re.Pattern[str]:
    digits = rf"([0-9a-f]{{{_HASH_CHARS}}})"
    return re.compile(rf"{re.escape(doc_id)}\.{digits}\.{suffix}")


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _jsonl(chunks: list[Chunk]) -> str:
    return "".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in chunks)


def _parents_json(key: dict[str, Any], parents: dict[str, ParentSection], checksum: str) -> str:
    payload = {
        "key": key,
        "chunks_sha256": checksum,
        "parents": {k: p.to_dict() for k, p in parents.items()},
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _prune_stale(chunks_dir: Path, doc_id: str, keep_hash: str) -> None:
    """Delete this document's cache files made from an older parse output."""
    patterns = (_name_pattern(doc_id, "jsonl"), _name_pattern(doc_id, r"parents\.json"))
    for path in chunks_dir.iterdir():
        for pattern in patterns:
            match = pattern.fullmatch(path.name)
            if match and match.group(1) != keep_hash[:_HASH_CHARS]:
                path.unlink()


def write_cache(chunks_dir: Path, document: ChunkedDocument, key: dict[str, Any]) -> None:
    """Write a document's chunks and parents atomically, then prune older versions."""
    jsonl = _jsonl(document.chunks)
    parents = _parents_json(key, document.parents, _sha256(jsonl))
    _write_atomic(chunks_path(chunks_dir, document.doc_id, document.parse_hash), jsonl)
    _write_atomic(parents_path(chunks_dir, document.doc_id, document.parse_hash), parents)
    _prune_stale(chunks_dir, document.doc_id, document.parse_hash)


def _read(
    chunks_file: Path, parents_file: Path, doc_id: str
) -> tuple[ChunkedDocument, dict[str, Any]]:
    """(document, parents payload); raises OSError / ValueError / KeyError on a bad cache."""
    jsonl = chunks_file.read_text(encoding="utf-8")
    payload = json.loads(parents_file.read_text(encoding="utf-8"))
    if payload["chunks_sha256"] != _sha256(jsonl):
        raise ValueError("chunk file does not match its checksum")
    chunks = [Chunk.from_dict(json.loads(line)) for line in jsonl.splitlines() if line.strip()]
    parents = {k: ParentSection.from_dict(v) for k, v in payload["parents"].items()}
    return ChunkedDocument(doc_id, chunks, parents), payload


def read_cache(chunks_dir: Path, doc_id: str, key: dict[str, Any]) -> ChunkedDocument | None:
    """The cached document if it was built from exactly `key`; otherwise None."""
    digest = key["parse_hash"]
    files = (chunks_path(chunks_dir, doc_id, digest), parents_path(chunks_dir, doc_id, digest))
    if not all(f.is_file() for f in files):
        return None
    try:
        document, payload = _read(*files, doc_id)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if payload["key"] != key:
        return None
    document.parse_hash = digest
    return document


def chunk_cached(
    parsed: ParsedDocument,
    meta: DocMeta,
    config: ChunkConfig,
    boilerplate: Mapping[int, str] | None = None,
    *,
    force: bool = False,
) -> tuple[ChunkedDocument, str]:
    """(document, 'cached' | 'built'): reuse the cache when its key still matches."""
    flagged = boilerplate or {}
    key = cache_key(parsed, meta, config, flagged)
    if not force and (hit := read_cache(config.chunks_dir, meta.doc_id, key)) is not None:
        return hit, CACHED
    document = chunk_document(parsed, meta, config, flagged)
    write_cache(config.chunks_dir, document, key)
    return document, BUILT


def load_chunks(doc_id: str, config: ChunkConfig | None = None) -> ChunkedDocument:
    """The cached chunks of `doc_id` (no key check, no rebuilding).

    Raises FileNotFoundError when nothing is cached; run `python -m rag.chunking build`.
    """
    chunks_dir = (config or ChunkConfig()).chunks_dir
    pattern = _name_pattern(doc_id, "jsonl")
    found = [p for p in chunks_dir.glob("*.jsonl") if pattern.fullmatch(p.name)]
    if not found:
        raise FileNotFoundError(f"no cached chunks for {doc_id!r} in {chunks_dir}")
    latest = max(found, key=lambda p: (p.stat().st_mtime, p.name))
    digest = pattern.fullmatch(latest.name)
    assert digest is not None  # `found` only holds names the pattern matches
    document, payload = _read(latest, parents_path(chunks_dir, doc_id, digest.group(1)), doc_id)
    document.parse_hash = payload["key"]["parse_hash"]
    return document
