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
    expand_siblings: bool = True  # False = never expand (same as EXPAND_MODE=off)
    # procedural: only for how-to questions (is_procedural); always: any retrieved numbered step
    expand_mode: Literal["procedural", "always", "off"] = "procedural"
    expand_top_n: int = 8  # only the best N hits can pull their siblings in (8 = every hybrid hit)
    expand_max: int = 4  # at most this many chunks added in total
    expand_max_tokens: int = 700  # approx tokens of added chunks in total
    query_synonyms: bool = True  # append policy terms for the seller's wording (synonyms.toml)
    # Cross-encoder reranker (hybrid only, see rag/retrieval/rerank.py): re-orders the top fused
    # candidates and orders the hits (the scores are also recorded as signals, never gated on).
    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-base"  # best on dev; about +0.5 s per query
    rerank_candidates: int = 20  # top fused candidates scored by the reranker
    rerank_batch: int = 16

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
    # readwrite: replay stored replies (default); writeonly: always call the model but still store;
    # off: no cache at all (an honest speed test)
    llm_cache_mode: Literal["readwrite", "writeonly", "off"] = "readwrite"
    prompt_version: str = "answer_v7"  # file name (without .md) in rag/generation/prompts/
    # Prompts from answer_v7 on (the default) make the model state first whether the sources
    # answer the question
    # (`sufficiency`: yes / partly / no). True: a 'no' is an abstention (claims and questions to
    # the seller are dropped). False: the verdict is only displayed and the claims are kept.
    sufficiency_abstain: bool = True

    # Hard relevance floor (basic and hybrid, see rag/floor.py): when even the best dense cosine
    # similarity of the query is below the floor, nothing is retrieved at all, no sources are
    # shown and the LLM is not called ("unrelated question"). One floor per mode (the two
    # chunkings have different similarity scales). Calibrated by `eval.calibrate_floor`: always
    # below the lowest answerable dev/test case, so it never blocks a known-answerable question.
    # It is independent of the confidence gate below (floor first, then gate).
    retrieval_floor_enabled: bool = True
    retrieval_floor_dense_hybrid: float = 0.62
    retrieval_floor_dense_basic: float = 0.52

    # Confidence gate (hybrid only, see rag/gate.py): abstain without the LLM when the retrieval
    # evidence is clearly weak. Deliberately conservative: each threshold sits just below the
    # lowest value any answerable golden case (dev + test) has, so it fires only on clearly
    # unsupported questions. Revisit with `eval.calibrate_gate` when documents are added.
    # The reranker scores are recorded as signals but are NOT part of the rule (AUC no better
    # than dense/coverage).
    gate_enabled: bool = True
    gate_dense_min: float = 0.64  # abstain when the best dense cosine similarity is below this
    gate_coverage_min: float = 0.14  # ...or the idf-weighted question-term coverage is below this

    # Agent (rag/agents, `rag.ask --mode agentic`, see docs/agent.md). All have safe defaults.
    theta_step: float = 0.9  # GATE 1: classification confidence c1 below this is a gate failure
    gate1_enforce: bool = False  # False = shadow mode: record `gate1_shadow_fail`, keep going
    agent_max_rounds: int = 3  # retrieve rounds before the loop gives up (LOW_RETRIEVAL)
    agent_token_cap: int = 6000  # LLM tokens (in + out) a run may use before it stops (BUDGET)
    agent_wall_clock_s: float = 90.0  # seconds a run may take before it stops (BUDGET)
    trace_dir: Path = Path("data/cache/traces")  # one JSONL file per agent run (gitignored)
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator(
        "model_cache_dir",
        "embed_cache_dir",
        "index_dir",
        "qdrant_path",
        "llm_cache_dir",
        "trace_dir",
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
