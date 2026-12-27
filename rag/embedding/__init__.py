"""Embedding providers. `get_embedding_provider` returns a disk-cached embedder."""

import re

from rag.embedding.base import EmbeddingProvider, EmbeddingUnavailable
from rag.embedding.cache import CachedEmbedder, EmbeddingCache
from rag.embedding.local import LocalEmbeddingProvider
from rag.settings import RagSettings


def get_embedding_provider(settings: RagSettings) -> CachedEmbedder:
    """The configured provider wrapped in the per-model embedding cache (model loads lazily)."""
    if settings.embedding_provider != "local":
        raise NotImplementedError(
            f"embedding provider {settings.embedding_provider!r} is not implemented yet; "
            "use EMBEDDING_PROVIDER=local"
        )
    provider = LocalEmbeddingProvider(
        settings.embedding_model, settings.model_cache_dir, settings.embedding_batch_size
    )
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", settings.embedding_model)
    return CachedEmbedder(provider, EmbeddingCache(settings.embed_cache_dir / f"{slug}.sqlite3"))


__all__ = [
    "CachedEmbedder",
    "EmbeddingCache",
    "EmbeddingProvider",
    "EmbeddingUnavailable",
    "LocalEmbeddingProvider",
    "get_embedding_provider",
]
