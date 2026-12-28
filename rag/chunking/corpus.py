"""Chunk the whole corpus: manifest metadata + parse cache + quality gates + boilerplate + cache."""

from dataclasses import dataclass, field

from rag.chunking.boilerplate import find_boilerplate
from rag.chunking.cache import chunk_cached
from rag.chunking.config import ChunkConfig
from rag.chunking.models import ChunkedDocument, DocMeta
from rag.corpus.inventory import gather
from rag.corpus.manifest import CorpusEntry, build_manifest, dedup_inputs, select_documents
from rag.parsing.models import ParsedDocument
from rag.parsing.quality import check_documents


@dataclass
class CorpusChunking:
    """Result of chunking a corpus: the documents, how each was obtained, and what was skipped."""

    documents: dict[str, ChunkedDocument] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)  # doc_id -> 'cached' | 'built'
    skipped: dict[str, list[str]] = field(default_factory=dict)  # doc_id -> reasons


def meta_from_entry(entry: CorpusEntry) -> DocMeta:
    """Chunk metadata from a corpus manifest entry."""
    return DocMeta(
        doc_id=entry.doc_id,
        title=entry.title,
        doc_type=entry.doc_type,
        scope=entry.scope,
        source_url=entry.source_url,
        version=entry.version,
        last_updated=entry.last_updated,
        effective_date=entry.effective_date,
    )


def passing_documents(
    config: ChunkConfig, scope: str | None = None
) -> tuple[list[tuple[CorpusEntry, ParsedDocument]], dict[str, list[str]]]:
    """(documents that pass the quality gates, doc_id -> reasons for the skipped ones).

    Both chunkers (clause-aware and fixed-size) start from this, so they index the same documents.
    """
    inventory = gather(config.paths)
    manifest, _ = build_manifest(config.paths, inventory)
    parsed = {doc.doc_id: doc for doc in dedup_inputs(inventory)}
    skipped: dict[str, list[str]] = {}
    candidates: list[tuple[CorpusEntry, ParsedDocument]] = []
    for entry in select_documents(manifest, scope=scope, latest_only=False):
        doc = parsed.get(entry.doc_id)
        if doc is None:
            reason = f"no usable parse output (status {entry.parse_status}): run rag.parsing"
            skipped[entry.doc_id] = [reason]
        else:
            candidates.append((entry, doc))
    reports = check_documents([doc for _, doc in candidates])
    passing: list[tuple[CorpusEntry, ParsedDocument]] = []
    for pair, report in zip(candidates, reports, strict=True):
        if report.errors:
            skipped[pair[0].doc_id] = [f"quality gate: {e}" for e in report.errors]
        else:
            passing.append(pair)
    return passing, skipped


def chunk_corpus_report(
    config: ChunkConfig | None = None, *, scope: str | None = None, force: bool = False
) -> CorpusChunking:
    """Chunk every parsed document that passes the parsing quality gates.

    `scope` ('real' | 'synthetic') limits the run; boilerplate is then judged only against the
    selected documents, so a synthetic-only run does not depend on the real corpus. Documents
    with no usable parse output, or with quality-gate errors, are skipped and listed.
    """
    config = config or ChunkConfig()
    passing, skipped = passing_documents(config, scope)
    result = CorpusChunking(skipped=skipped)
    flagged = find_boilerplate([doc for _, doc in passing], config.boilerplate_min_docs)
    for entry, doc in sorted(passing, key=lambda pair: pair[0].doc_id):
        meta = meta_from_entry(entry)
        document, status = chunk_cached(doc, meta, config, flagged.get(entry.doc_id), force=force)
        result.documents[entry.doc_id] = document
        result.status[entry.doc_id] = status
    return result


def chunk_corpus(
    config: ChunkConfig | None = None, *, scope: str | None = None, force: bool = False
) -> dict[str, ChunkedDocument]:
    """doc_id -> chunked document for the whole corpus (see `chunk_corpus_report`)."""
    return chunk_corpus_report(config, scope=scope, force=force).documents
