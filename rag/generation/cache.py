"""Disk cache for LLM replies: one sqlite file, temperature-0 calls only.

Key = sha256 of (model, system, user, schema, generation options). A call with temperature above
zero is meant to vary, so it is never cached (and never served from the cache). Errors are not
cached either. Standard library only.
"""

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from rag.generation.llm import LLMProvider, LLMResult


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
    ) -> None:
        self._provider = provider
        self._default_model = default_model
        self._options = options
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, text TEXT NOT NULL, "
            "model TEXT NOT NULL, prompt_tokens INTEGER NOT NULL, "
            "completion_tokens INTEGER NOT NULL)"
        )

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
        options = {**self._options, "temperature": temperature, "seed": seed}
        key = cache_key(model or self._default_model, system, user, schema, options)
        row = self._db.execute(
            "SELECT text, model, prompt_tokens, completion_tokens FROM llm_cache WHERE key = ?",
            (key,),
        ).fetchone()
        if row is not None:
            return LLMResult(*row, latency_s=time.perf_counter() - started, cached=True)
        result = self._provider.complete(
            system, user, model=model, schema=schema, temperature=temperature, seed=seed
        )
        self._db.execute(
            "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?)",
            (key, result.text, result.model, result.prompt_tokens, result.completion_tokens),
        )
        self._db.commit()
        return result

    def close(self) -> None:
        self._db.close()
