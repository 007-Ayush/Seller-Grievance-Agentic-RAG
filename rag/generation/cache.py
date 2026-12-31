"""Disk cache for LLM replies: one sqlite file, temperature-0 calls only.

Key = sha256 of (model, system, user, schema, generation options). A call with temperature above
zero is meant to vary, so it is never cached (and never served from the cache). Errors are not
cached either, and neither is a stream that did not finish. `complete` and `stream` share keys, so
a reply stored by one is a hit for the other. Standard library only.

`read=False` never serves from the cache (every call is live, `cached` is always False) but, with
`write=True`, still stores the fresh reply for later runs; `write=False` too means no cache at all.
"""

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rag.generation.llm import Delta, Done, LLMProvider, LLMResult, StreamEvent

REPLAY_CHUNK_CHARS = 24  # a cache hit is replayed as a few small deltas, not one big one


def cache_key(
    model: str, system: str, user: str, schema: dict[str, Any] | None, options: dict[str, Any]
) -> str:
    payload = json.dumps([model, system, user, schema, options], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CachedLLM:
    """Wraps a provider. `options` are the provider-level settings that change the reply
    (context size, token cap); they are part of the key so a config change is a cache miss.
    """

    def __init__(
        self,
        provider: LLMProvider,
        path: Path,
        *,
        default_model: str,
        options: dict[str, Any],
        read: bool = True,
        write: bool = True,
    ) -> None:
        self._provider = provider
        self._default_model = default_model
        self._options = options
        self._read = read
        self._write = write
        path.parent.mkdir(parents=True, exist_ok=True)
        # The demo UI runs each script pass in a new thread; calls are serialised by the caller.
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, text TEXT NOT NULL, "
            "model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL, "
            "completion_tokens INTEGER NOT NULL)"
        )

    def _key(
        self,
        system: str,
        user: str,
        model: str | None,
        schema: dict[str, Any] | None,
        temperature: float,
        seed: int | None,
    ) -> str:
        options = {**self._options, "temperature": temperature, "seed": seed}
        return cache_key(model or self._default_model, system, user, schema, options)

    def _lookup(self, key: str) -> tuple[Any, ...] | None:
        return self._db.execute(
            "SELECT text, model, prompt_tokens, completion_tokens FROM llm_cache WHERE key = ?",
            (key,),
        ).fetchone()

    def _store(self, key: str, result: LLMResult) -> None:
        self._db.execute(
            "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?)",
            (key, result.text, result.model, result.prompt_tokens, result.completion_tokens),
        )
        self._db.commit()

    def complete(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> LLMResult:
        if temperature > 0:
            return self._provider.complete(
                system, user, model=model, schema=schema, temperature=temperature, seed=seed
            )
        started = time.perf_counter()
        key = self._key(system, user, model, schema, temperature, seed)
        row = self._lookup(key) if self._read else None
        if row is not None:
            return LLMResult(*row, latency_s=time.perf_counter() - started, cached=True)
        result = self._provider.complete(
            system, user, model=model, schema=schema, temperature=temperature, seed=seed
        )
        if self._write:
            self._store(key, result)
        return result

    def peek(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> LLMResult | None:
        """The stored reply for exactly this call, or None. NEVER contacts the provider.

        For tools that want a reply only if an earlier run already paid for it (the label
        review shows cached proposals without ever calling the model). Same key as `complete`.
        """
        if temperature > 0 or not self._read:
            return None
        started = time.perf_counter()
        row = self._lookup(self._key(system, user, model, schema, temperature, seed))
        if row is None:
            return None
        return LLMResult(*row, latency_s=time.perf_counter() - started, cached=True)

    def stream(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> Iterator[StreamEvent]:
        """A hit is replayed as small deltas and a `Done(cached=True)`; a miss streams from the
        provider and is stored only once its `Done` arrives (temperature 0 only).
        """
        if temperature > 0:
            yield from self._provider.stream(
                system, user, model=model, schema=schema, temperature=temperature, seed=seed
            )
            return
        started = time.perf_counter()
        key = self._key(system, user, model, schema, temperature, seed)
        row = self._lookup(key) if self._read else None
        if row is not None:
            text = row[0]
            for start in range(0, len(text), REPLAY_CHUNK_CHARS):
                yield Delta(text[start : start + REPLAY_CHUNK_CHARS])
            yield Done(LLMResult(*row, latency_s=time.perf_counter() - started, cached=True))
            return
        for event in self._provider.stream(
            system, user, model=model, schema=schema, temperature=temperature, seed=seed
        ):
            if isinstance(event, Done) and self._write:
                self._store(key, event.result)
            yield event

    def close(self) -> None:
        self._db.close()
