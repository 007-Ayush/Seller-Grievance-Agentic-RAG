# Ingest and search

```sh
uv sync                                  # first time: installs fastembed, qdrant-client, rank-bm25
uv run python -m rag.parsing             # parse the corpus (once, or after adding documents)
uv run python -m rag.ingest              # chunk, embed, build the index  (--scope real|synthetic|all, --rebuild)
uv run python -m rag.search "my account was suspended for late shipments"
```

Search options: `--mode dense|bm25|hybrid|basic` (default hybrid; `basic` is dense search over the
fixed-size chunks), `--scope real|synthetic|all` (default
`real`), `--doc-type T`, `-k 5`, `--text` (print whole chunks instead of 200-character snippets).
Each result shows score, document, section path, clause ref, kind, last-updated date and a snippet.
Real and synthetic documents are never mixed unless you pass `--scope all`.

## What it does

- **Ingest** chunks the corpus (reusing the chunk cache, see [chunking.md](chunking.md)), embeds
  chunks that were not embedded before, and rebuilds the index. Documents that fail the parsing
  quality gates are skipped and listed. It is idempotent; a re-run only embeds changed chunks.
  `--scope` limits what goes **into the index**, and each run replaces the whole index.
  `--rebuild` ignores the chunk cache (the embedding cache is keyed by text, so it stays valid).
- **Search** runs dense (Qdrant cosine) and BM25, fuses them with reciprocal rank fusion
  (`RRF_K=60`, 20 candidates each), multiplies by the chunk weight (boilerplate counts half), and
  keeps one hit per `dedup_group`.
- BM25 keeps numbers and clause refs such as `6(c)` as single tokens and folds simple plurals.

## Where things live (all gitignored)

| Path | Content |
|---|---|
| `data/cache/models/` | embedding model files, downloaded once |
| `data/cache/embeddings/<model>.sqlite3` | vectors keyed by sha256(model + embed text) |
| `data/cache/chunks/` | chunk cache (JSONL + parents JSON) |
| `data/cache/chunks_fixed/` | fixed-size chunks for the basic-RAG baseline (see [ask.md](ask.md)) |
| `data/cache/index/bm25.json` | tokenised corpus and chunk payloads for BM25 |
| `data/cache/index/index_info.json` | model, dimension, chunk count, build time, chunk config hash, fixed collection and its chunk count |
| `data/qdrant/` | embedded Qdrant: collection `chunks` (point id = UUID5 of the chunk id) and `chunks_fixed` |

Search refuses to run if the configured model differs from `index_info.json`; just re-ingest.

## First run

The first ingest downloads `BAAI/bge-small-en-v1.5` (about 130 MB) from Hugging Face into
`data/cache/models/`. Behind a proxy, set `HTTPS_PROXY` first. Later runs work offline.

## Settings (environment variables or `.env`)

`EMBEDDING_PROVIDER=local` (`openai` is not implemented yet), `EMBEDDING_MODEL`,
`EMBEDDING_BATCH_SIZE=32`, `MODEL_CACHE_DIR`, `EMBED_CACHE_DIR`, `INDEX_DIR`, `QDRANT_PATH`,
`RRF_K=60`, `DENSE_TOP_N=20`, `BM25_TOP_N=20`. Defined in `rag/settings.py`.

## Inspecting results

Use `--text` to read whole chunks, `--mode bm25` or `--mode dense` to see which retriever finds what,
and `python -m rag.chunking show --doc <id>` to compare against the chunks themselves.
