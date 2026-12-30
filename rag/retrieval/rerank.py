"""A local cross-encoder reranker (fastembed, ONNX): re-orders hybrid candidates and gives the gate
a stronger relevance signal than embedding similarity.

A bi-encoder embeds the question and each passage separately; a cross-encoder reads the question
and one passage together and outputs one relevance score for the pair, which separates "answers
this" from "merely on a related topic" much better. The scores are raw logits (not 0..1), so
thresholds on them are calibrated on that raw scale (`python -m eval.calibrate_gate`). The model
is downloaded once into `model_cache_dir` and works offline afterwards. Nothing is cached here:
scoring 20 short passages takes well under a second.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from rag.chunking.models import Chunk
from rag.retrieval.hit import Hit
from rag.settings import RagSettings

MAX_PASSAGE_WORDS = 360  # about 480 tokens: the models read at most 512 tokens, question included
UNAVAILABLE_NOTE = "rerank unavailable: using RRF order"


class RerankerUnavailable(RuntimeError):
    """The reranker model cannot be loaded (not installed, offline on first use) or failed."""


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage (higher = more relevant), in the same order."""
        ...


def passage_text(chunk: Chunk) -> str:
    """'<doc title> > <section path>' then the chunk text, cut to `MAX_PASSAGE_WORDS` words."""
    heading = " > ".join([chunk.doc_title, *chunk.section_path])
    return f"{heading}\n{' '.join(chunk.text.split()[:MAX_PASSAGE_WORDS])}"


class LocalCrossEncoder:
    """fastembed's `TextCrossEncoder`, loaded on first use. Deterministic and batched."""

    def __init__(self, model_name: str, cache_dir: Path, batch_size: int = 16) -> None:
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._model: Any = None
        self._failure: str | None = None  # a failed load is remembered: no retry on every query

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if self._failure:
            raise RerankerUnavailable(self._failure)
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            self._failure = "fastembed (with TextCrossEncoder) is not installed: run `uv sync`"
            raise RerankerUnavailable(self._failure) from exc
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextCrossEncoder(
                model_name=self.model_name, cache_dir=str(self._cache_dir)
            )
        except Exception as exc:  # fastembed raises assorted errors on download problems
            self._failure = (
                f"could not load reranker model {self.model_name!r}: {exc}\n"
                "The first run downloads it from Hugging Face, so check the network/proxy. "
                f"Once downloaded it is cached in {self._cache_dir} and works offline."
            )
            raise RerankerUnavailable(self._failure) from exc
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        model = self._load()
        try:
            scores = model.rerank(query, list(passages), batch_size=self._batch_size)
            return [float(s) for s in scores]
        except Exception as exc:
            raise RerankerUnavailable(f"reranker {self.model_name!r} failed: {exc}") from exc

    def close(self) -> None:
        """Nothing to release explicitly (the ONNX session goes away with the object)."""


def get_reranker(settings: RagSettings) -> LocalCrossEncoder:
    """The configured reranker (loads lazily, so it is cheap to create even when unused)."""
    return LocalCrossEncoder(settings.rerank_model, settings.model_cache_dir, settings.rerank_batch)


def rerank_candidates(
    query: str, candidates: Sequence[Hit], reranker: Reranker
) -> tuple[list[Hit], list[float]]:
    """(candidates best first by reranker score with `rerank_score` set, all scores best first).

    Ties keep the incoming (RRF) order. Raises `RerankerUnavailable`.
    """
    scores = reranker.score(query, [passage_text(hit.chunk) for hit in candidates])
    if len(scores) != len(candidates):
        raise RerankerUnavailable(f"reranker returned {len(scores)} scores for {len(candidates)}")
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
    ranked = [
        replace(candidates[i], rerank_score=scores[i], rank=position)
        for position, i in enumerate(order, start=1)
    ]
    return ranked, sorted(scores, reverse=True)
