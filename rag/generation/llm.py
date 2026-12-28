"""The LLM provider interface: one `complete` call, a result with usage numbers, friendly errors."""

from dataclasses import dataclass
from typing import Any, Protocol


class LLMUnavailable(RuntimeError):
    """The LLM cannot be used right now (server down, model missing, timeout, ...).

    The message is written for the person at the terminal, so the CLIs print it as is.
    """


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool = False


class LLMProvider(Protocol):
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
        """One chat completion. `schema` (a JSON schema) asks for structured JSON output."""
        ...
