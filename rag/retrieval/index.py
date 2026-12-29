"""The search index: embedded Qdrant (dense vectors) plus BM25 (keywords), both rebuilt per ingest.

Layout (all gitignored): Qdrant files in `settings.qdrant_path` (collection `chunks` for the
clause-aware chunks, `chunks_fixed` for the fixed-size baseline chunks); `bm25.json` (tokenised
corpus, chunk ids and chunk payloads, no pickle) and `index_info.json` in `settings.index_dir`.
`index_info.json` is written last, so a half-built index is reported as "not built".
"""

import json
import re
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from typing import Any

from rag.chunking.models import Chunk
from rag.retrieval.siblings import SiblingMap, build_sibling_map
from rag.settings import RagSettings

COLLECTION = "chunks"
COLLECTION_FIXED = "chunks_fixed"
UPSERT_BATCH = 256

_STOPWORDS = frozenset(
    "a an the and or of to in is are was were be for on at by with that this it as".split()
)
# Clause refs like 6(c) or 11(a)(ii); dotted refs/numbers like 3.c or 1.5; plain words/numbers.
_TOKEN = re.compile(r"\d+(?:\([a-z0-9]{1,4}\))+|\d+(?:\.[a-z0-9]+)+|[a-z0-9]+")


class IndexProblem(RuntimeError):
    """Base class for errors the CLIs show as one friendly line."""


class MissingDependency(IndexProblem):
    pass


class IndexNotBuilt(IndexProblem):
    pass


class IndexMismatch(IndexProblem):
    pass


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; keeps clause refs (6(c)); drops stopwords; folds plurals."""
    tokens = (_fold(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS)
    return list(tokens)


def _fold(token: str) -> str:
    """Crude plural folding (shipments -> shipment) so BM25 matches singular and plural."""
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def point_id(chunk_id: str) -> str:
    """Qdrant wants UUIDs or ints: derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def qdrant_modules() -> tuple[Any, Any]:
    """(QdrantClient, qdrant_client.models), imported lazily with a friendly error."""
    try:
        from qdrant_client import QdrantClient, models
    except ImportError as exc:
        raise MissingDependency("qdrant-client is not installed: run `uv sync`") from exc
    return QdrantClient, models


def _bm25_class() -> Any:
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise MissingDependency("rank-bm25 is not installed: run `uv sync`") from exc
    return BM25Okapi


def require_dependencies() -> None:
    """Raise `MissingDependency` now, rather than after minutes of embedding."""
    qdrant_modules()
    _bm25_class()


@dataclass(frozen=True)
class IndexInfo:
    model: str
    dim: int
    chunk_count: int
    built_at: str
    chunk_config: str
    fixed_collection: str | None = None  # set once the fixed-size baseline collection exists
    fixed_chunk_count: int = 0


def _fill_collection(
    client: Any, name: str, chunks: list[Chunk], vectors: list[list[float]]
) -> None:
    """(Re)create Qdrant collection `name` and upsert one point per chunk."""
    _, models = qdrant_modules()
    if client.collection_exists(name):
        client.delete_collection(name)
    vectors_config = models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE)
    client.create_collection(collection_name=name, vectors_config=vectors_config)
    for start in range(0, len(chunks), UPSERT_BATCH):
        batch = zip(
            chunks[start : start + UPSERT_BATCH],
            vectors[start : start + UPSERT_BATCH],
            strict=True,
        )
        points = [
            models.PointStruct(id=point_id(c.chunk_id), vector=v, payload=c.to_dict())
            for c, v in batch
        ]
        client.upsert(collection_name=name, points=points)


def build_index(
    chunks: list[Chunk],
    vectors: list[list[float]],
    model_name: str,
    chunk_config_hash: str,
    settings: RagSettings,
) -> IndexInfo:
    """Recreate the Qdrant collection and the BM25 file from `chunks` and their vectors."""
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("need one vector per chunk, and at least one chunk")
    require_dependencies()  # fail before touching anything if a library is missing
    client_class, _ = qdrant_modules()
    settings.info_path.unlink(missing_ok=True)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = client_class(path=str(settings.qdrant_path))
    try:
        _fill_collection(client, COLLECTION, chunks, vectors)
    finally:
        client.close()
    _write_bm25(chunks, settings)
    info = IndexInfo(
        model=model_name,
        dim=len(vectors[0]),
        chunk_count=len(chunks),
        built_at=datetime.now(UTC).isoformat(timespec="seconds"),
        chunk_config=chunk_config_hash,
    )
    settings.info_path.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
    return info


def build_fixed_index(
    chunks: list[Chunk], vectors: list[list[float]], settings: RagSettings
) -> IndexInfo:
    """Add the fixed-size baseline collection (dense only) and record it in `index_info.json`.

    Run after `build_index`, which writes the info file this updates.
    """
    if not chunks or len(chunks) != len(vectors):
        raise ValueError("need one vector per chunk, and at least one chunk")
    info = _read_info(settings)
    client_class, _ = qdrant_modules()
    client = client_class(path=str(settings.qdrant_path))
    try:
        _fill_collection(client, COLLECTION_FIXED, chunks, vectors)
    finally:
        client.close()
    info = replace(info, fixed_collection=COLLECTION_FIXED, fixed_chunk_count=len(chunks))
    settings.info_path.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
    return info


def _read_info(settings: RagSettings) -> IndexInfo:
    if not settings.info_path.is_file():
        raise IndexNotBuilt("no search index yet: run `uv run python -m rag.ingest`")
    return IndexInfo(**json.loads(settings.info_path.read_text(encoding="utf-8")))


def _write_bm25(chunks: list[Chunk], settings: RagSettings) -> None:
    payload = {
        "chunk_ids": [c.chunk_id for c in chunks],
        "tokens": [tokenize(c.embed_text) for c in chunks],
        "chunks": [c.to_dict() for c in chunks],
    }
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    settings.bm25_path.write_text(json.dumps(payload), encoding="utf-8")


class Index:
    """A loaded index: the chunk list, a BM25 model and (lazily) the embedded Qdrant client.

    `siblings` maps (doc_id, parent section path) to the step chunks under it, built from the
    chunk payloads already stored for BM25 (see `rag.retrieval.siblings`).
    """

    def __init__(
        self, info: IndexInfo, chunks: list[Chunk], bm25: Any, settings: RagSettings
    ) -> None:
        self.info = info
        self.chunks = chunks
        self.bm25 = bm25
        self.siblings: SiblingMap = build_sibling_map(chunks)
        self._settings = settings
        self._client: Any = None

    def client(self) -> Any:
        """The Qdrant client (embedded mode allows one open client per directory)."""
        if self._client is None:
            client_class, _ = qdrant_modules()
            self._client = client_class(path=str(self._settings.qdrant_path))
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def load_index(settings: RagSettings, expected_model: str | None = None) -> Index:
    """Open the index; refuse when it was built with a different embedding model."""
    if not settings.info_path.is_file() or not settings.bm25_path.is_file():
        raise IndexNotBuilt("no search index yet: run `uv run python -m rag.ingest`")
    info = _read_info(settings)
    if expected_model is not None and info.model != expected_model:
        raise IndexMismatch(
            f"the index was built with {info.model!r} but the configured model is "
            f"{expected_model!r}: run `uv run python -m rag.ingest` again"
        )
    data = json.loads(settings.bm25_path.read_text(encoding="utf-8"))
    chunks = [Chunk.from_dict(item) for item in data["chunks"]]
    return Index(info, chunks, _bm25_class()(data["tokens"]), settings)
