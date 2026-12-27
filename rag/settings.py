"""Retrieval-side settings: one small object, overridable by environment variables or `.env`.

Kept separate from `app.core.config` on purpose: `rag/` must not need the web app's secrets or
database URL. Relative paths are resolved against the repository root, so the commands behave the
same from any working directory. Everything below `data/cache` and `data/qdrant` is gitignored.
"""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class RagSettings(BaseSettings):
    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    model_cache_dir: Path = Path("data/cache/models")  # fastembed downloads land here
    embed_cache_dir: Path = Path("data/cache/embeddings")  # one sqlite file per model
    index_dir: Path = Path("data/cache/index")  # BM25 corpus + index_info.json
    qdrant_path: Path = Path("data/qdrant")  # embedded Qdrant (no server)
    rrf_k: int = 60
    dense_top_n: int = 20
    bm25_top_n: int = 20

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("model_cache_dir", "embed_cache_dir", "index_dir", "qdrant_path")
    @classmethod
    def _relative_to_repo_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else REPO_ROOT / value

    @property
    def bm25_path(self) -> Path:
        return self.index_dir / "bm25.json"

    @property
    def info_path(self) -> Path:
        return self.index_dir / "index_info.json"


def get_settings() -> RagSettings:
    return RagSettings()
