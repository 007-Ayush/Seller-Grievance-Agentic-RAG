"""Chunking parameters in one frozen object, so a config change is one fingerprint change."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.corpus.inventory import CorpusPaths


@dataclass(frozen=True)
class ChunkConfig:
    """Size limits are *approximate tokens* (words * 1.3), not a real tokenizer's count.

    `paths` says where the corpus and the caches live; it does not change what a chunk looks
    like, so it is left out of equality and of the cache fingerprint.
    """

    max_tokens: int = 350
    overlap_tokens: int = 50
    min_tokens: int = 40
    parent_max_tokens: int = 1500
    boilerplate_min_docs: int = 3
    boilerplate_weight: float = 0.5
    preamble_label: str = "Preamble"  # section name for text that precedes the first heading
    paths: CorpusPaths = field(default_factory=CorpusPaths.default, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("overlap_tokens must be at least 0 and below max_tokens")
        if not 0 <= self.min_tokens <= self.max_tokens:
            raise ValueError("min_tokens must be between 0 and max_tokens")
        if self.parent_max_tokens < self.max_tokens:
            raise ValueError("parent_max_tokens must be at least max_tokens")
        if self.boilerplate_min_docs < 2:
            raise ValueError("boilerplate_min_docs must be at least 2")

    @property
    def chunks_dir(self) -> Path:
        return self.paths.cache / "chunks"

    def shape(self) -> dict[str, Any]:
        """Every setting that changes the chunks' content (everything except `paths`)."""
        return {
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
            "min_tokens": self.min_tokens,
            "parent_max_tokens": self.parent_max_tokens,
            "boilerplate_min_docs": self.boilerplate_min_docs,
            "boilerplate_weight": self.boilerplate_weight,
            "preamble_label": self.preamble_label,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.shape(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
