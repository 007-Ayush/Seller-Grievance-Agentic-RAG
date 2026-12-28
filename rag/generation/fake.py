"""A deterministic stand-in for an LLM, for tests: canned replies, in order, and a call log."""

from typing import Any

from rag.generation.llm import LLMResult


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

    def close(self) -> None:
        """Nothing to release (lets the CLI close it like a real, cached provider)."""
