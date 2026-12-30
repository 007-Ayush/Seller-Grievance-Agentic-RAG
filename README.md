# Seller Grievance Agentic RAG

An agentic retrieval-augmented generation (RAG) proof of concept that helps draft responses to seller
grievances (account suspensions, fee disputes, prohibited-product removals). It reads versioned,
clause-level chunks of public marketplace policy documents, cites the exact clause, version and
effective date behind every claim, and abstains or escalates when the evidence is missing or
conflicting. A human always stays in the loop: the agent drafts and cites, it never acts.

> **Disclaimer:** This is a proof of concept built on public seller-policy documents. It is decision
> support only, not legal advice, and is not affiliated with or endorsed by Walmart.

**Status:** Week 1 starting; see [`plan.md`](plan.md).

## What it does

- **Classifies** the grievance (suspension, fee dispute, prohibited product, product claim, other) and its urgency.
- **Retrieves clauses** across versioned documents with hybrid search (dense + BM25, fused with RRF), with `doc_type` and `as_of` filters.
- **Grades the evidence and drafts a cited answer**, checking coverage, cross-document conflicts and missing seller facts.
- **Abstains or escalates** when there is no support or the sources conflict, and verifies each claim against its cited clause.

## Agent flow

```mermaid
flowchart LR
    A[classify] --> B[decompose]
    B --> C[retrieve loop]
    C --> D[grade evidence]
    D --> E{decide}
    E -- gaps, retry --> C
    E -- enough --> F[draft]
    E -- no support / conflict --> G[abstain / escalate]
    F --> H[verify]
```

## Systems compared

All three run on the same golden set; C runs 3 times per case because agent decisions vary.

| System | What it does |
|---|---|
| **A: Basic RAG** | Fixed chunks, dense top-5, one-shot answer |
| **B: Hybrid RAG** | Clause-aware chunks, BM25 + dense + RRF, version filter |
| **C: Agentic RAG** | Decomposition, tool loop, evidence grading, abstain/escalate, citation verification |

## Repo layout

```text
rag/            pure Python, no FastAPI imports
  parsing/ chunking/ embedding/ retrieval/ generation/ agents/
eval/           golden set, metrics, run results
experiments/    one script or notebook per week
data/           corpus/ (raw documents), qdrant/ and cache/ (local only)
app/            Phase 1 secured backend (FastAPI)
docs/archive/   Phase 1 backend write-up
plan.md         the four-week plan
SOURCES.md      URL, retrieval date and version for every document
```

## Phase 1 backend

`app/` is a FastAPI backend with JWT auth and owner-isolated datasets, Alembic migrations, 64 tests
and CI. It is unchanged and will be wired in at the demo stage. See the
[Phase 1 deep dive](docs/archive/phase-1/README.md).

## Getting started

These commands set up the Phase 1 backend, the only runnable part today:

```sh
uv sync
cp .env.example .env   # then set SECRET_KEY
uv run alembic upgrade head
uv run pytest
```

## Ingest and search

Build the local index and query it (no LLM yet, just ranked clauses). Details in
[`docs/ingest.md`](docs/ingest.md); the first ingest downloads a small embedding model.

```sh
uv sync
uv run python -m rag.parsing
uv run python -m rag.ingest
uv run python -m rag.search "my account was suspended for late shipments"
```

## Ask

A cited answer from a local LLM (Ollama, default `qwen3:30b-a3b-instruct-2507-q4_K_M`), in two retrieval modes. Details in
[`docs/ask.md`](docs/ask.md).

```sh
ollama serve &                          # then: ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M
uv run python -m rag.ingest             # also builds the fixed-chunk collection for --mode basic
uv run python -m rag.ask "my account was suspended for late shipments" --mode hybrid
uv run python -m rag.ask "my account was suspended for late shipments" --mode basic
```

## Evaluation

A golden set and an A (basic) vs B (hybrid) comparison on retrieval and answer quality. Details in
[`docs/evaluation.md`](docs/evaluation.md).

```sh
uv run python -m eval.run --retrieval-only        # no LLM, fast; dev split only
uv run python -m eval.run --verbose               # both modes, with answers (needs Ollama)
uv run python -m eval.generate_cases --n 30       # optional: draft more cases locally
uv run python -m eval.review                      # accept or edit the drafts by hand (--accept-all skips the questions)
```

## Demo UI

A Streamlit page over the same pipeline: pick a mode, ask, read the cited claims and the retrieved
chunks. Details in [`docs/demo.md`](docs/demo.md).

```sh
uv sync
ollama serve &                          # the UI needs Ollama running
uv run streamlit run demo/app.py        # opens http://127.0.0.1:8501
```

Do not run `rag.ingest` while the UI is open: embedded Qdrant allows one process per folder. Stop
the UI, ingest, start it again.

## Corpus

Raw real documents are not committed (`data/corpus/real/` is gitignored). See
[`data/corpus/README.md`](data/corpus/README.md) for how to add documents and
[`SOURCES.md`](SOURCES.md) for where each one came from.

- **Data management:** scope tags, versioning, manifest, audit and cache rules are in
  [`docs/data-management.md`](docs/data-management.md) (`python -m rag.corpus audit`).

## Plan

See [`plan.md`](plan.md) for the goal, design, four-week schedule and definition of done.
