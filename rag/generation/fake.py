"""A deterministic stand-in for an LLM, for tests: canned replies, in order, and a call log."""

from collections.abc import Iterator
from typing import Any

from rag.generation.llm import Delta, Done, LLMResult, StreamEvent

STREAM_CHUNK_CHARS = 8  # `stream` hands the canned text out in pieces this small


class FakeLLM:
    """Returns `replies` one by one (the last one repeats). `calls` records every request."""

    def __init__(self, replies: list[str], model: str = "fake-model") -> None:
        if not replies:
            raise ValueError("FakeLLM needs at least one reply")
        self._replies = replies
        self._model = model
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "system": system,
                "user": user,
                "model": model,
                "schema": schema,
                "temperature": temperature,
            }
        )
        text = self._replies[min(len(self.calls), len(self._replies)) - 1]
        return LLMResult(text, model or self._model, 10, 5, 0.01)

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
        result = self.complete(
            system, user, model=model, schema=schema, temperature=temperature, seed=seed
        )
        for start in range(0, len(result.text), STREAM_CHUNK_CHARS):
            yield Delta(result.text[start : start + STREAM_CHUNK_CHARS])
        yield Done(result)

    def close(self) -> None:
        """Nothing to release (lets the CLI close it like a real, cached provider)."""
