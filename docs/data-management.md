# Data management

How the corpus is stored, tagged, versioned and checked **before** anything is chunked or
embedded. Everything here is plain files plus two small CLIs; no database, no network.

```sh
uv run python -m rag.parsing                 # parse real + synthetic into data/cache/parsed
uv run python -m rag.corpus audit            # is the corpus consistent? (exit 1 on any ERROR)
uv run python -m rag.corpus sync-sources     # append skeleton rows to SOURCES.md
uv run python -m rag.corpus manifest         # write data/cache/manifest.json + dedup_report.json
uv run python -m rag.corpus clean [--yes]    # list (or delete) cache outputs with no source file
```

## Folder layout and git rules

| Path | Holds | In git? |
|---|---|---|
| `data/corpus/real/` | Public documents saved by hand (PDF) | **No.** Gitignored, never published |
| `data/corpus/synthetic/` | Fictional documents we wrote (Markdown with front matter) | Yes |
| `data/cache/` | `parsed/` (JSON + Markdown per document), `manifest.json`, `dedup_report.json` | No. Rebuildable |
| `SOURCES.md` | One row per file: URL, retrieval date, version, terms checked | Yes |

Real documents are kept for personal, local use under each site's terms. They are never
committed, uploaded or republished, and parsed text from them stays in the gitignored cache.
Only synthetic documents may leave the machine, so they are the basis for any shareable demo.

Next step after parsing: chunking, see [chunking.md](chunking.md).

## Scope tags and synthetic-only demo mode

Every parsed document carries `scope` (`real` | `synthetic`) and `local_only` (`True` for real,
`False` for synthetic). The folder decides the scope; the audit fails if a file disagrees.
`select_documents(manifest, scope="synthetic")` returns only the shareable documents, which is
the "synthetic-only demo mode" later steps will build on.

## Naming

`<doc_type>__<short-name>__<YYYY-MM-DD>.<ext>`, for example
`agreement__acme-seller-agreement__2026-01-15.md`. Many real files are hand-named, so the audit only
*suggests* a name (WARN) and never renames anything.

## Versioning

Three fields describe a document across time, one more links versions:

- `doc_family`: stable id shared by every version (`prohibited-alcohol`). Derived from the
  `doc_id` by dropping the date unless front matter says otherwise.
- `version` + `effective_date`: order versions. **Real** docs: `version` is the page's
  last-updated ISO date. **Synthetic** docs: both come from front matter.
- `supersedes` (optional): the `doc_id` this one replaces.

`is_latest` marks the newest member of each family (by effective date or last-updated, then by
natural version order, so `1.10` beats `1.9`) and never a document that another one supersedes.

## Synthetic front matter

Flat `key: value` lines between `---` fences (no YAML library; quotes, `true/false`, dates and an
empty value are understood). Required: `doc_id`, `title`, `doc_type`, `version`,
`effective_date`, `synthetic: true`. Optional: `doc_family`, `supersedes`, `source_url`.
Numbered headings and sub-clauses `(a)`, `(i)` get a `clause_ref` such as `6(c)(ii)`; PDF numbered
headings get one too (`3.C`).

## Manifest schema

`data/cache/manifest.json` has one entry per document: `doc_id`, `doc_family`, `canonical_name`,
`file`, `scope`, `local_only`, `doc_type`, `title`, `last_updated`, `version`, `effective_date`,
`date_confirmed`, `source_url`, `retrieved_on`, `terms_checked`, `sha256`, `size_bytes`, `pages`,
`parse_status` (`fresh|outdated|stale|missing`), `parser_version`, `duplicate_blocks`,
`supersedes`, `is_latest`, `notes`.

## Adding a document

1. Save the PDF into `data/corpus/real/` (or write the Markdown into `data/corpus/synthetic/`).
2. Name it as above.
3. `python -m rag.corpus audit`. An `unknown-doc` ERROR means the PDF needs an entry in
   `rag/parsing/registry.py`.
4. `python -m rag.corpus sync-sources`, then fill in **Source URL**, **Retrieved on** and
   **Terms of use checked** in `SOURCES.md` by hand. Sync only appends and never edits a row.
5. `python -m rag.parsing` (quality gates must pass).
6. `python -m rag.corpus manifest`.

## How caches invalidate

A parsed output is reused only when `source_sha256`, `parser_version` and `schema_version` all
match. Edit the file or bump a version and it is reparsed; `python -m rag.parsing --force`
reparses everything. Outputs whose source no longer exists are reported by `audit` and removed
by `clean --yes`.

## Quality gates (parsing CLI, exit 1 on any error)

Errors: title missing; fewer than 5 blocks; leftover web chrome (`Sign In`, `Bookmark`,
`Reading time`, `Walmart Digital Museum`); duplicate `doc_id`. Warnings: Learn guide without
`last_updated` (Terms of Use exempt); table with fewer than 2 rows; FAQ with an empty answer; a
block over 1,200 words (hint for the chunker).

## Audit findings

| Level | Code | Meaning |
|---|---|---|
| ERROR | `unknown-doc` | PDF has no registry entry |
| ERROR | `unsupported-file-type` | not `.pdf` / `.md` |
| ERROR | `scope-mismatch` | real file in `synthetic/` or the reverse |
| ERROR | `front-matter`, `front-matter-fields` | unreadable front matter / required key missing |
| ERROR | `duplicate-file` | two files with the same sha256 |
| ERROR | `doc-id-collision` | two files resolve to the same `doc_id` |
| ERROR | `sources-row-missing` | no `SOURCES.md` row (run `sync-sources`) |
| ERROR | `cache-source-changed` | file changed after it was parsed (reparse) |
| ERROR | `local-only-violation` | a real document is not `local_only` |
| WARN | `non-canonical-name` | file name differs from the suggested one |
| WARN | `source-url-todo`, `terms-unchecked` | provenance not filled in yet (real docs only) |
| WARN | `date-unconfirmed` | the date is inferred, not printed (Terms of Use) |
| WARN | `cache-outdated` | parsed by an older parser/schema |
| WARN | `stale-cache-output` | cache output with no source file (`clean`) |
| INFO | `not-parsed` | no parse output yet |
| INFO | `sources-row-orphan` | `SOURCES.md` row without a file |
| INFO | `duplicate-blocks` | near-duplicate text in other documents |

Near-duplicates: 8-word shingles, blocks of at least 25 words, at least 0.9 contained in another
document of a *different* family. It is information for chunking and eval, not an error.

## Git hygiene

- `.gitignore` keeps real documents (`*.pdf`, `data/corpus/real/*`) local-only: they are under a personal-use licence and must never be committed.
- Secrets (`.env`, `.env.*`; `.env.example` stays tracked), caches (`data/cache/`, `data/qdrant/`) and eval output (`eval/results/*`, except `.gitkeep` and `REPORT.md`) are ignored too.
- CI runs a guard step first: it fails the build if any tracked file is a PDF, a `.env`, or under `data/cache/`.
- Audit locally: `git ls-files -ci --exclude-standard` lists tracked files that the ignore rules would ignore; it should print nothing.
- Audit locally: `git ls-files | grep -Ei '\.pdf$|(^|/)\.env$'` should also print nothing.
