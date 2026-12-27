"""Disk cache for document embeddings: one sqlite file per model, float32 blobs.

Key = sha256(model name + embed text), so an unchanged chunk is never embedded twice, and a
model change starts a fresh cache file. Standard library only.
"""

import hashlib
import sqlite3
from array import array
from collections.abc import Callable
from pathlib import Path

from rag.embedding.base import EmbeddingProvider

_SQLITE_MAX_VARIABLES = 500
_EMBED_BATCH = 64


def embed_key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\0{text}".encode()).hexdigest()


def _encode(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def _decode(blob: bytes) -> list[float]:
    values = array("f")
    values.frombytes(blob)
    return values.tolist()


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vec BLOB NOT NULL)"
        )

    def get_many(self, keys: list[str]) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        for start in range(0, len(keys), _SQLITE_MAX_VARIABLES):
            part = keys[start : start + _SQLITE_MAX_VARIABLES]
            marks = ",".join("?" * len(part))
            query = f"SELECT key, vec FROM embeddings WHERE key IN ({marks})"
            found.update({key: _decode(blob) for key, blob in self._db.execute(query, part)})
        return found

    def put_many(self, items: dict[str, list[float]]) -> None:
        rows = [(key, _encode(vector)) for key, vector in items.items()]
        self._db.executemany("INSERT OR REPLACE INTO embeddings (key, vec) VALUES (?, ?)", rows)
        self._db.commit()

    def close(self) -> None:
        self._db.close()


class CachedEmbedder:
    """Wraps a provider; `hits` / `computed` count texts served from cache vs newly embedded."""

    def __init__(self, provider: EmbeddingProvider, cache: EmbeddingCache) -> None:
        self._provider = provider
        self._cache = cache
        self.hits = 0
        self.computed = 0

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    @property
    def dim(self) -> int:
        return self._provider.dim

    def embed_documents(
        self, texts: list[str], progress: Callable[[int, int], None] | None = None
    ) -> list[list[float]]:
        keys = [embed_key(self.model_name, t) for t in texts]
        found = self._cache.get_many(sorted(set(keys)))
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in found:
                missing.setdefault(key, text)
        self.hits += sum(key in found for key in keys)
        self.computed += len(missing)
        todo = list(missing.items())
        for start in range(0, len(todo), _EMBED_BATCH):
            batch = todo[start : start + _EMBED_BATCH]
            vectors = self._provider.embed_documents([text for _, text in batch])
            fresh = {key: vec for (key, _), vec in zip(batch, vectors, strict=True)}
            self._cache.put_many(fresh)
            found.update(fresh)
            if progress:
                progress(min(start + _EMBED_BATCH, len(todo)), len(todo))
        return [found[key] for key in keys]

    def embed_query(self, text: str) -> list[float]:
        return self._provider.embed_query(text)

    def close(self) -> None:
        self._cache.close()
