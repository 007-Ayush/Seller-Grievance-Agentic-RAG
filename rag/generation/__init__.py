"""Answer generation: an LLM provider interface, an Ollama provider, a disk cache, cited answers.

`get_llm` returns the configured provider wrapped in the temperature-0 reply cache.
"""

from rag.generation.cache import CachedLLM
from rag.generation.fake import FakeLLM
from rag.generation.llm import LLMProvider, LLMResult, LLMUnavailable
from rag.generation.ollama import OllamaProvider
from rag.settings import RagSettings


def get_llm(settings: RagSettings) -> CachedLLM:
    """The configured provider behind the reply cache (the server is only contacted on a miss)."""
    if settings.llm_provider != "ollama":
        raise NotImplementedError(
            f"LLM provider {settings.llm_provider!r} is not implemented yet; "
            "use LLM_PROVIDER=ollama"
        )
    provider = OllamaProvider(
        settings.ollama_host,
        settings.llm_model_main,
        num_ctx=settings.llm_num_ctx,
        max_tokens=settings.llm_max_tokens,
        timeout_s=settings.llm_timeout_s,
    )
    return CachedLLM(
        provider,
        settings.llm_cache_path,
        default_model=settings.llm_model_main,
        options={"num_ctx": settings.llm_num_ctx, "num_predict": settings.llm_max_tokens},
    )


__all__ = [
    "CachedLLM",
    "FakeLLM",
    "LLMProvider",
    "LLMResult",
    "LLMUnavailable",
    "OllamaProvider",
    "get_llm",
]
