# Ask: cited answers from a local LLM

```sh
ollama serve                              # once, in its own terminal (or in the background)
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M   # once, the default answer model (about 19 GB)
ollama pull qwen2.5:7b                    # once, the default fast model (about 5 GB)
uv run python -m rag.ingest               # builds both collections (see docs/ingest.md)
uv run python -m rag.ask "My account was suspended for late shipments. What can I do?"
uv run python -m rag.ask "..." --mode basic --show-context
LLM_MODEL_MAIN=qwen2.5:7b uv run python -m rag.ask "..."   # another model for one command
```

Options: `--mode basic|hybrid` (default hybrid), `-k N` (chunks; default 5 basic, 8 hybrid),
`--scope real|synthetic|all` (default `real`), `--model NAME` (LLM for this run; overrides
`LLM_MODEL_MAIN`, same effect as setting that variable), `--show-context` (print exactly what the
model is given), `--json` (one JSON object instead of text), `--stream` (see below). Every run
starts with the banner *Decision support only. Check the cited sources.*

## Streaming

`uv run python -m rag.ask "..." --stream` prints the sources right after retrieval, then types the
claim texts as the model writes them (under "Drafting (not yet checked against the sources)"),
then prints the usual final answer with citations, quotes and flags. Without `--stream` nothing
changes: one wait, then the answer. `--stream` is ignored with `--json`.

How it works: `LLMProvider.stream` yields `Delta(text)` pieces and one `Done(result)`; Ollama is
called with `stream: true` and its line-by-line JSON is read as it arrives.
`rag.generation.partial.progress` reads the half-written JSON to find the claim texts. A
temperature-0 reply is stored in the cache only when the stream finished, and a cache hit is
replayed in small pieces. A reply that is not valid JSON is retried once without streaming.
`run_ask_stream` (in `rag/pipeline.py`) is the generator behind both `run_ask` and the demo; the
embedded Qdrant client is closed before the model starts.

## Modes

| Mode | Chunks | Retrieval |
|---|---|---|
| `basic` (Version A) | fixed windows of about 300 tokens, 50 overlap, structure ignored (collection `chunks_fixed`) | dense top-5 |
| `hybrid` (Version B) | clause-aware chunks (collection `chunks`) | BM25 + dense + RRF, boilerplate weight, duplicates collapsed, top-8 |

Both modes use the same embeddings, the same prompt and the same model, so differences in the
answer come from retrieval. With no hits the command says so and does not call the model.

## Hybrid helpers: sibling steps and synonyms

Both are deterministic (no LLM call) and affect **hybrid only**; basic stays the untouched baseline.

**Sibling expansion** (`--no-expand` to turn it off; it also turns off the ordering below). When
one of the best 8 hits (`EXPAND_TOP_N`) is a numbered step (its section path ends in
`Step <n> ...`), that step anchors a **procedure block**: the section's intro chunk, then every
numbered step of the section in step-number order (several chunks of one step keep document
order). Steps that were not retrieved are added; steps that were retrieved on their own move into
the block, so nothing appears twice. At most 4 chunks and about 700 tokens are added in total;
boilerplate is skipped. The block sits where its best-ranked member was. For how-to wording ("how
do I", "steps", "process", "reverify", ... see `is_procedural` in `rag/retrieval/query.py`) the best
block goes to the very front, so its chunks get labels `C1..Cn` (`procedure_first` in `--json`).
Added chunks are labelled *expanded step*, have no score, and make the context longer than `-k`.
The blocks come from the chunks already stored in `bm25.json`, so nothing needs re-ingesting.
Settings: `EXPAND_SIBLINGS=true`, `EXPAND_TOP_N=8`, `EXPAND_MAX=4`, `EXPAND_MAX_TOKENS=700`.

**Synonyms** (`--no-synonyms` to turn it off). Sellers say "reverify", the documents say "appeal" or
"reinstate". Rules in `rag/retrieval/synonyms.toml` (`triggers`, `adds`, optional `note` and
`ambiguous`; matched on whole words) append the document terms to the question for BOTH the BM25 and
the dense query (at most 12 added words; the question itself is never changed). The CLI prints
`Interpreted as: ...` and `Search terms added: ...`. The `note`s are also sent to the model as one
line (`Interpretation of the seller's wording: ...`), with an instruction to name the interpretation
in `not_covered` when a rule is `ambiguous`. Setting: `QUERY_SYNONYMS=true`. To add a rule, append a
`[[rule]]` block to the file.

```sh
uv run python -m rag.ask "How do I reverify an account which has been suspended?" --mode hybrid --stream
uv run python -m rag.search ".." --mode hybrid --no-expand --no-synonyms   # the plain ranking
```

## Output

Retrieved sources, then **Answer** (the numbered claims), **Not covered**, **Missing information**
and a footer (mode, model, tokens, latency, cache hit or miss, `claims verified X/Y`). Each claim
lists its sources and the verbatim quote the model says supports it:

```text
1. <claim>
   [1] Document title > Section > Subsection (updated 2026-01-15)
   [2] Document title > Section > Q: the FAQ question (updated 2026-01-15)
   quote: "a short excerpt copied from the cited chunk"
   ! quote not found in cited source        (only when flagged)
```

The real documents have no numbered clauses, so a citation is the document title, the section path
(plus the FAQ question) and the last-updated date. The synthetic Acme agreement also shows
`[clause 6(c)]`. The model cites context labels (`C1`, `C2`, ...) and gives a quote per claim; the
code then checks both. Labels that do not exist are dropped, and a claim left with none is flagged
`! no valid citation`. A quote is compared after lowercasing and removing punctuation, curly
quotes and extra spaces; if it is not a substring of any cited chunk the claim is flagged
`! quote not found in cited source`. Quotes from table-row chunks (rendered as
`[header | value]` cells) cannot be substrings, so they are checked per word instead: at least 90%
of the quote's content words must be in the row, and every number, percentage or amount in the
quote must be in the row. `claims verified X/Y` counts claims with a valid citation and
a verified quote. The model writes no free-text summary, so everything printed under Answer is a
claim with a source. With `--json` the
answer also carries `claims_total`, `claims_supported` and `citations_valid_rate`. An answer that
is not valid JSON is retried once; after a second failure the command prints the reason.
In `basic` mode fixed windows have no section, so those citations show the title only.

## Prompt versions

The system prompt is a versioned file in `rag/generation/prompts/`. `PROMPT_VERSION` (default
`answer_v4`) picks the file. `answer_v4` (current) is `answer_v3` plus three rules: when the
context holds a relevant numbered procedure, write one claim per step, in order, each starting
"Step N:" and quoting that step (up to 8 claims, procedure claims first); never apply a rule, limit
or deadline of one process to another (not even in parentheses in `not_covered` / `missing_info`);
`missing_info` holds only questions about the seller's own situation, never about what the policy
requires. `answer_v3` is `answer_v2` plus rules against silent gaps
and over-claiming: split the question and put every unanswered part in `not_covered`; use only
facts the seller stated (conditional claims plus `missing_info` otherwise); never be stronger than
the quote; keep different processes (seller-fulfilled vs WFS, listing vs account, suspension vs
termination) in separate claims; say when a named document is not among the sources; no fee
arithmetic (quote the rates, mark "calculation needed"); `missing_info` only when it would change
the answer, at most 3. `answer_v2` asked for 3-6 atomic claims with quotes, `not_covered` for
unanswerable parts of the question and `missing_info` as questions to the seller. `answer_v1` is
kept for comparison, but it does not ask for quotes, so its claims show as `quote not found`.
Changing the version or the model re-runs the LLM (the reply cache key includes the prompt).

## What is cached (all gitignored)

| Path | Content |
|---|---|
| `data/cache/chunks_fixed/` | fixed-size chunks, one JSONL per document |
| `data/cache/llm/llm.sqlite3` | model replies for temperature-0 calls, keyed by sha256(model, prompts, schema, options); repeated questions answer instantly |

## Settings (environment variables or `.env`)

`LLM_PROVIDER=ollama`, `LLM_MODEL_MAIN=qwen3:30b-a3b-instruct-2507-q4_K_M` (answers),
`LLM_MODEL_FAST=qwen2.5:7b` (cheap steps; unused until the agent steps),
`OLLAMA_HOST=http://127.0.0.1:11434`,
`LLM_NUM_CTX=8192`, `LLM_MAX_TOKENS=1400`, `LLM_TIMEOUT_S=180`, `LLM_CACHE_DIR=data/cache/llm`,
`PROMPT_VERSION=answer_v4`.
To use another model, run `ollama pull <name>`, then either `LLM_MODEL_MAIN=<name> uv run
python -m rag.ask ...`, set it in `.env`, or pass `--model <name>`. Settings are read from the
environment and `.env` (names are the field names in upper case, no prefix), and the model used is
shown in the output footer. Calls to Ollama never
use a proxy. If a reply looks cut off, raise `LLM_MAX_TOKENS`.
