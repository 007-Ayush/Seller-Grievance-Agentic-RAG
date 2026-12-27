# Chunking

Parsed documents (`data/cache/parsed`) become retrievable chunks. Standard library only, no
network. Code: `rag/chunking/`.

```sh
uv run python -m rag.chunking build            # chunk the corpus (uses the cache; --force rebuilds)
uv run python -m rag.chunking stats            # per document: chunks by kind, tokens min/median/max
uv run python -m rag.chunking show --doc acme  # print chunks of one document (--n 5); local use only
uv run python -m rag.chunking anomalies        # exit 1 if any error anomaly
```

Options on every subcommand: `--scope real|synthetic`, `--max-tokens`, `--overlap-tokens`,
`--min-tokens`. Output is counts and ids only, except `show`, which prints chunk text: never paste
it into committed files (the real corpus is local-only). Documents with parse-gate errors or no
parse output are skipped and listed as `SKIPPED`.

## Spec

- **Units:** one chunk per clause (a lettered clause keeps its `(i)`, `(ii)` sub-clauses), per FAQ
  question + answer, per table row. Headings never become chunks; they form `section_path`.
- **Table rows** are rendered so a row stands alone: `[Category | Firearms] [Status | Allowed] kits`
  (policy tables), `[Status | Pause] [Definition | ...]`, fee rows add `[Rate type | flat]`.
  A row without column headers is still emitted but flagged.
- **Size:** approximate tokens = words x 1.3 (half up). A clause over `max_tokens` is split at
  sentence boundaries with `overlap_tokens` of overlap; pieces keep `section_path`/`clause_ref` and
  get `part`/`parts`. A FAQ answer is split the same way, with the question repeated on each piece.
  Tiny adjacent paragraphs of one section (under `min_tokens`) are merged up to `max_tokens`;
  clauses, FAQs and table rows are never merged.
- **Ids:** `chunk_id = <doc_id>:<ordinal:04d>:<content_hash[:8]>`, `content_hash` = sha256 of the
  whitespace-normalised text. `embed_text = "<title> > <section path>\n<text>"`.
- **Parents:** `parent_id = <doc_id>:s:<hash of section path>`; `ChunkedDocument.parents` holds
  each section's text, capped at `parent_max_tokens`, cut at a paragraph boundary.
- **Boilerplate:** text/clause chunks whose paragraph recurs word for word (same normalised text)
  in 3+ documents get `boilerplate=True`, `weight=0.5` and a shared `dedup_group`. They are kept.
  Near-copies (a template where only a category name changes) are real content: not flagged,
  only reported by the `rag.corpus` dedup audit.
- Text before the first heading goes under the section `Preamble`.

## Config (`ChunkConfig`)

`max_tokens=350`, `overlap_tokens=50`, `min_tokens=40`, `parent_max_tokens=1500`,
`boilerplate_min_docs=3`, `boilerplate_weight=0.5`, `preamble_label="Preamble"`.

## API and cache

`chunk_document(parsed, meta, config)`, `chunk_corpus(config)` (manifest + parse cache + gates),
`chunk_corpus_report(config)` (also lists skipped documents), `load_chunks(doc_id, config)`.

Cache (gitignored): `data/cache/chunks/<doc_id>.<parse_hash8>.jsonl` plus
`<doc_id>.<parse_hash8>.parents.json`. The parents file stores the cache key (parse output, config,
metadata, boilerplate annotations) and a checksum of the JSONL; any mismatch rebuilds. Writes are
atomic and deterministic (same input, byte-identical files).

## Anomalies

Errors: `empty-text`, `over-max` (not for table rows), `no-section-path`, `parent-missing`,
`duplicate-id`, `table-row-no-headers`. Warnings: `over-max` on a table row (a row is never split),
`faq-no-answer`.
