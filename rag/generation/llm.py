"""The LLM provider interface: `complete` and `stream`, usage numbers, friendly errors."""

from collections.abc import Iterator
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


@dataclass(frozen=True)
class Delta:
    """A piece of the reply text, in order."""

    text: str


@dataclass(frozen=True)
class Done:
    """The last stream event: the complete reply (its `text` is every `Delta` joined)."""

    result: LLMResult


StreamEvent = Delta | Done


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
        """Like `complete`, but yields `Delta`s as text arrives and ends with one `Done`.

        A stream that stops before `Done` (error, or the consumer closing it) is incomplete and
        must never be treated as a reply.
        """
        ...
