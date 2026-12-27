"""Local embeddings with fastembed (ONNX, no PyTorch). The model is downloaded once into
`cache_dir` (data/cache/models by default) and reused afterwards."""

from pathlib import Path
from typing import Any

from rag.embedding.base import EmbeddingUnavailable

# BGE retrieval models expect this instruction on queries (not on documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalEmbeddingProvider:
    def __init__(self, model_name: str, cache_dir: Path, batch_size: int = 32) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model: Any = None
        self._dim: int | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = self._listed_dim() or len(self.embed_query("dimension probe"))
        return self._dim

    def _listed_dim(self) -> int | None:
        """Vector size from fastembed's model list (no download); None if it is not listed."""
        try:
            from fastembed import TextEmbedding

            listed = TextEmbedding.list_supported_models()
            return next(int(m["dim"]) for m in listed if m["model"] == self._model_name)
        except Exception:  # any failure just means "ask the model instead"
            return None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise EmbeddingUnavailable("fastembed is not installed: run `uv sync`") from exc
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(model_name=self._model_name, cache_dir=str(self._cache_dir))
        except Exception as exc:  # fastembed raises assorted errors on download problems
            raise EmbeddingUnavailable(
                f"could not load embedding model {self._model_name!r}: {exc}\n"
                "The first run downloads it from Hugging Face, so check the network/proxy. "
                f"Once downloaded it is cached in {self._cache_dir} and works offline."
            ) from exc
        return self._model

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        return [vector.tolist() for vector in model.embed(texts, batch_size=self._batch_size)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([BGE_QUERY_PREFIX + text])[0]
