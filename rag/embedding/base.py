"""The embedding provider interface."""

from typing import Protocol


class EmbeddingUnavailable(RuntimeError):
    """The embedder cannot run (library missing, model download failed, provider not built)."""


class EmbeddingProvider(Protocol):
    """Anything that turns text into vectors. Queries and documents may be embedded differently."""

    @property
    def model_name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...
