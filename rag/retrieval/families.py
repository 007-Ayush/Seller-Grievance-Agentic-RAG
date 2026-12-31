"""Document families: which documents (and so which chunks) belong to a family.

Why this module exists: every chunk payload in Qdrant and in `bm25.json` carries its `doc_id`, but
NOT its `doc_family`. Adding a payload field would mean re-indexing, and the plan forbids that
for routing. The corpus manifest (`data/cache/manifest.json`, written by
`python -m rag.corpus manifest`) already maps every `doc_id` to its `doc_family`, so the filter
looks the family up there: `doc_families` -> the set of allowed `doc_id`s -> an ordinary
`doc_id` filter (a Qdrant payload condition for dense, a membership test for BM25).

The manifest is read once per file version (path and modification time are the cache key), so a
re-generated manifest is picked up without restarting a long-lived process such as the demo.
"""

import json
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from rag.corpus.inventory import CorpusPaths
from rag.retrieval.index import IndexProblem

REBUILD_HINT = "run `uv run python -m rag.corpus manifest`"


class ManifestMissing(IndexProblem):
    """The manifest file that maps documents to families does not exist."""


class DocRef(NamedTuple):
    """The manifest facts about one document that routing and its evaluation need."""

    doc_id: str
    family: str
    scope: str
    title: str


def default_manifest_path() -> Path:
    """Where the CLI writes the manifest (`CorpusPaths.default().manifest_path`)."""
    return CorpusPaths.default().manifest_path


@lru_cache(maxsize=4)
def _read(path: str, mtime_ns: int) -> tuple[DocRef, ...]:
    """Every manifest entry as a `DocRef`; `mtime_ns` only keys the cache."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["entries"]
    return tuple(
        DocRef(e["doc_id"], e["doc_family"], e["scope"], e.get("title", "")) for e in entries
    )


def manifest_documents(path: Path | None = None) -> tuple[DocRef, ...]:
    """All documents of the corpus manifest (every version of every family)."""
    path = path or default_manifest_path()
    if not path.is_file():
        raise ManifestMissing(f"no corpus manifest at {path}: {REBUILD_HINT}")
    return _read(str(path), path.stat().st_mtime_ns)


def families_by_scope(path: Path | None = None) -> dict[str, frozenset[str]]:
    """Every document family of the corpus, grouped by scope (`real` / `synthetic`)."""
    grouped: dict[str, set[str]] = {}
    for doc in manifest_documents(path):
        grouped.setdefault(doc.scope, set()).add(doc.family)
    return {scope: frozenset(families) for scope, families in grouped.items()}


def corpus_families(path: Path | None = None) -> frozenset[str]:
    """Every document family of the corpus, whatever its scope."""
    return frozenset(doc.family for doc in manifest_documents(path))


def documents_in_families(families: Collection[str], path: Path | None = None) -> list[DocRef]:
    """The documents (all versions) of the given families, in manifest order.

    An unknown family name raises `ValueError` instead of quietly matching nothing: a typo in a
    routing file would otherwise look like "the corpus has no answer".
    """
    wanted = set(families)
    docs = manifest_documents(path)
    unknown = wanted - {doc.family for doc in docs}
    if unknown:
        raise ValueError(f"unknown document families {sorted(unknown)}; {REBUILD_HINT} if new")
    return [doc for doc in docs if doc.family in wanted]


def doc_ids_for_families(families: Collection[str], path: Path | None = None) -> frozenset[str]:
    """The `doc_id`s of all documents in the given families (what the search filters on)."""
    return frozenset(doc.doc_id for doc in documents_in_families(families, path))
