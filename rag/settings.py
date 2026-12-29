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
    # Hybrid-only retrieval helpers (both deterministic, no LLM call). Basic mode ignores them.
    expand_siblings: bool = True  # add the other numbered steps of a retrieved step
    expand_top_n: int = 8  # only the best N hits can pull their siblings in (8 = every hybrid hit)
    expand_max: int = 4  # at most this many chunks added in total
    expand_max_tokens: int = 700  # approx tokens of added chunks in total
    query_synonyms: bool = True  # append policy terms for the seller's wording (synonyms.toml)

    # Local LLM (Ollama). Two model slots: `main` writes answers, `fast` is for cheap steps
    # (classify, grade) in later steps. Both can be overridden by LLM_MODEL_MAIN / LLM_MODEL_FAST.
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model_main: str = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    llm_model_fast: str = "qwen2.5:7b"
    ollama_host: str = "http://127.0.0.1:11434"
    llm_num_ctx: int = 8192
    llm_max_tokens: int = 1400  # up to 8 claims with quotes (a numbered procedure) need room
    llm_timeout_s: int = 180
    llm_cache_dir: Path = Path("data/cache/llm")  # one sqlite file of temperature-0 replies
    prompt_version: str = "answer_v4"  # file name (without .md) in rag/generation/prompts/

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator(
        "model_cache_dir", "embed_cache_dir", "index_dir", "qdrant_path", "llm_cache_dir"
    )
    @classmethod
    def _relative_to_repo_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else REPO_ROOT / value

    @property
    def bm25_path(self) -> Path:
        return self.index_dir / "bm25.json"

    @property
    def info_path(self) -> Path:
        return self.index_dir / "index_info.json"

    @property
    def llm_cache_path(self) -> Path:
        return self.llm_cache_dir / "llm.sqlite3"


def get_settings() -> RagSettings:
    return RagSettings()
