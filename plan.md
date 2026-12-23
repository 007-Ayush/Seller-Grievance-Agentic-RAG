# Seller Grievance Agentic RAG: POC Plan

> **Status:** planning. Supersedes the earlier analytics plan (still in Git history).
> **Approach:** RAG quality first. Scripts and notebooks before web server and workers.
> **Disclaimer:** POC built on public seller-policy documents. Decision support only. Not legal advice. Not affiliated with or endorsed by Walmart.

## 1. Goal

Given a seller's grievance (suspension, fee dispute, removed listing, prohibited product), the system:
1. finds the applicable policy clauses across several documents,
2. checks the evidence (gaps, conflicts),
3. drafts a response with a citation on every claim,
4. **abstains or escalates to a human** when the corpus does not cover the case.

**Central question:** does an agentic retrieval flow beat plain RAG on accuracy, citation quality and correct abstention, and at what latency and cost?

**Non-goals (POC):** deciding cases, taking actions for the seller, real seller data, Celery/Redis, Neo4j, multi-user deployment.

## 2. Why agentic RAG (and not a bigger autonomous system)

- Policy change is a data-freshness problem. For the POC it is handled by **re-ingesting** the changed document (the new copy replaces the old one), not by more autonomy.
- A human stays in the loop. The agent drafts and cites. It never acts.
- The agent still earns its place: decomposing a case, following cross-references, grading evidence, deciding when to stop or abstain.

## 3. Three systems compared

| Version | What it does |
|---|---|
| **A: Basic RAG** | Fixed chunks, dense top-5, one-shot answer |
| **B: Hybrid RAG** | Clause-aware chunks, BM25 + dense + RRF, doc_type/scope filters |
| **C: Agentic RAG** | Decomposition, tool loop, evidence grading, abstain/escalate, citation verification |

All three run on the same golden set. Version C runs 3 times per case because agent decisions vary.

## 4. How it works (implementation design)

### 4.1 Ingestion (synchronous script)
- Parse PDF/HTML with PyMuPDF plus a custom cleaner (strip web-page chrome, rebuild tables by column position). Keep headings and numbering.
- **Clause-aware chunking:** one chunk per clause or sub-section, with the section path preserved. Long clauses are split with overlap. Each chunk keeps a `parent_id` (its section).
- **Embeddings are local BGE** (`BAAI/bge-small-en-v1.5` first; `bge-base-en-v1.5` as an experiment, compared on the golden set). They sit behind a provider interface (`EMBEDDING_PROVIDER=local|openai`, default `local`). OpenAI is optional and only for the synthetic corpus. All real-corpus processing is local, so no corpus text leaves the machine. Cache embeddings on disk keyed by chunk hash.
- Store vectors in embedded Qdrant (`QdrantClient(path="data/qdrant")`, no Docker). Store BM25 index and chunk metadata in local files.

**Chunk metadata:** `chunk_id, doc_id, doc_title, doc_type (guide|policy|fee_schedule|terms|agreement), source_url, version, last_updated, effective_date, section_path, clause_ref, parent_id, text`.

### 4.2 Policy changes
- Re-ingesting a changed document **replaces the old copy**.
- Chunk metadata keeps `version`, `last_updated` and `effective_date` as passive fields. Citations show doc, clause and the "last updated" date (informational).
- No version selection and no historical answers. Versioned retrieval (keeping old versions, `as_of` queries) is a possible future extension.
- Optional later: a watcher that flags changed source pages. It notifies only. It never acts.

### 4.3 Retrieval
- Dense search (Qdrant) + BM25 (`rank_bm25`), fused with RRF (k=60).
- Metadata filters: `doc_type`, `scope`.
- Parent expansion: return the parent section for context when a clause is too short.
- Optional: cross-encoder reranker if time allows.

### 4.4 Agent (LangGraph)
**State:** `case_text, classification, sub_questions, evidence[], conflicts[], missing_info[], iteration, decision, draft, citations[], trace[]`.

**Nodes:**
1. `classify`: grievance type (suspension, fee dispute, prohibited product, product claim, other) and urgency.
2. `decompose`: 1-4 sub-questions (applicable rule, deadline, process, required evidence).
3. `retrieve` (tool loop).
4. `grade_evidence`: per sub-question relevance, coverage, conflicts between documents, missing facts from the seller.
5. `decide`: **enough** goes to draft; **gaps and iteration < 3** goes back to retrieve with a rewritten query; **no support or conflict** goes to abstain/escalate.
6. `draft`: response with steps, deadlines and a citation per claim.
7. `verify`: check every claim against its cited clause. Unsupported claims are removed or flagged.

**Tools:**
- `search_documents(query, doc_type?, scope?)`
- `open_document(doc_id, section?)`
- `find_in_document(doc_id, term)`
- `get_clause(doc_id, clause_ref)`: follows "see Section X" cross-references

**Guards:** max 3 retrieval iterations, token cap per case, temperature 0, prompts stored as versioned files in `rag/agents/prompts/`.

**Output (JSON):** `classification, applicable_clauses[], answer, steps[], citations[], missing_info[], conflicts[], confidence, escalate (bool), trace`.

### 4.5 Evaluation (first-class)
**Golden set (~32 synthetic grievances, drafted from the corpus and reviewed by you):**
- ~15 answerable, ~4 multi-clause, ~6 partial (missing seller facts), ~5 out-of-scope, ~2 conflict cases.
- Each case has: expected clauses, expected outcome (answer / partial / abstain), notes.

**Metrics:** Recall@5, MRR, citation precision and recall (clause level), abstention accuracy, faithfulness (LLM judge, spot-checked by hand), latency, tokens and cost per case.

**Output:** a results table of A vs B vs C, plus an honest write-up even if C does not win.

## 5. Repo layout

```
rag/            pure Python, no FastAPI imports
  parsing/ chunking/ embedding/ retrieval/ generation/ agents/
eval/           golden set, metrics, run results
demo/           Streamlit demo UI
experiments/    one script or notebook per experiment
data/corpus/    GITIGNORED raw documents
data/qdrant/    GITIGNORED vector store
SOURCES.md      committed: URL, retrieval date, version for every document
app/            existing Phase 1 backend (untouched until the demo wrapper)
```

## 6. Implementation steps (demo-first)

Each step ends with something runnable. Steps 1-3 give a working demo; the rest make it good and measurable.

### Step 1: Corpus and index
**Build:** Collect documents (section 7) and write `SOURCES.md`. Parse (PyMuPDF), then clause-aware chunks, then local BGE embeddings (`BAAI/bge-small-en-v1.5`, disk cache), then embedded Qdrant + BM25 index. Everything runs locally; no corpus text leaves the machine.  
**Note:** parsing is custom (clean chrome + table-aware) because the sources are web print-outs; see `rag/parsing/`.  
**Deliverable:** `uv run python -m rag.ingest`  
**Done when:**
- [ ] Documents are collected and listed in `SOURCES.md`; `data/` is gitignored
- [ ] Chunks inspected by hand (section path, clause ref, metadata look right)
- [ ] Re-running ingest is fast (embedding cache hit) and idempotent

**Corpus management** (before any RAG work; see `docs/data-management.md`):
- Manifest (`python -m rag.corpus manifest`): one entry per document with `doc_family`, `version`, `effective_date`, `is_latest`, sha256 and parse status
- Audit (`python -m rag.corpus audit`): fails on unknown, duplicate, mis-scoped or unrecorded files; warns on names, missing URLs and stale caches
- `sync-sources`: appends skeleton rows to `SOURCES.md` (append-only, idempotent)
- Dedup: near-duplicate paragraphs across documents, reported as information for chunking
- Scope tags: `real` (local only, gitignored) vs `synthetic` (committed), enabling a synthetic-only demo mode

**Files:** `rag/parsing/`, `rag/chunking/`, `rag/embedding/`, `rag/retrieval/index.py`, `rag/ingest.py`

### Step 2: Hybrid search and basic RAG
**Build:** BM25 + dense + RRF, `doc_type`/`scope` filters, answer with clause-level citations, generated by a local model via Ollama behind a provider interface (`LLM_PROVIDER=ollama|openai`, default `ollama`; OpenAI is optional and only for the synthetic corpus). Version A (baseline) and Version B (hybrid) paths are switchable by flag.  
**Deliverable:** `python -m rag.search "q"` and `python -m rag.ask "case text" --mode basic|hybrid`  
**Done when:**
- [ ] `rag.search` prints top clauses with score
- [ ] `rag.ask` returns an answer with a citation (doc, clause, last updated) per claim
- [ ] `--mode basic` and `--mode hybrid` give visibly different retrieval

**Files:** `rag/retrieval/`, `rag/generation/`

### Step 3: Demo UI v0 (MILESTONE: first demoable product)
**Build:** Streamlit app: paste a grievance, pick a mode (basic / hybrid / agentic, disabled until step 5), see the answer, cited clauses with last-updated date, and the retrieved chunks.  
**Deliverable:** `uv run streamlit run demo/app.py`  
**Done when:**
- [ ] A pasted grievance returns an answer with cited clauses and retrieved chunks
- [ ] Mode selector works for basic and hybrid; agentic is shown as disabled
- [ ] Someone else can run the demo from the README commands

**Files:** `demo/app.py`

### Step 4: Golden set and eval harness
**Build:** LLM-drafted cases from corpus clauses (`eval/generate_cases.py`), plus 10 hand-written cases, then human review into `eval/golden.jsonl` (schema in section 4.5). Mix: answerable ~15, multi-clause ~4, partial ~6, out-of-scope ~5, conflict ~2. Metrics: Recall@5, MRR, citation precision/recall, abstention accuracy. Results go to `eval/results/`.  
**Deliverable:** `python -m eval.run --mode basic|hybrid`, and a baseline A vs B table  
**Done when:**
- [ ] `eval/golden.jsonl` is reviewed by hand and matches the schema
- [ ] Both modes run end to end and write results to `eval/results/`
- [ ] A vs B baseline table is recorded

**Files:** `eval/generate_cases.py`, `eval/golden.jsonl`, `eval/run.py`, `eval/results/`

### Step 5: Agent v1 (LangGraph)
**Build:** State, nodes `classify`, `decompose`, `retrieve` (tool loop), `draft`. Tools: `search_documents`, `open_document`, `find_in_document`, `get_clause`. Guards: max 3 iterations, token cap, temperature 0. The LLM is the local Ollama model behind the same `LLM_PROVIDER` interface. Prompts live in `rag/agents/prompts/`. Every step is written to a trace.  
**Deliverable:** `python -m rag.ask "case" --mode agentic`; the UI enables agentic mode with a trace panel  
**Done when:**
- [ ] The agent runs end to end and respects the iteration and token caps
- [ ] The trace shows each node and tool call
- [ ] The UI agentic mode shows answer, citations and trace

**Files:** `rag/agents/`, `rag/agents/prompts/`, `demo/app.py`

### Step 6: Reliability
**Build:** `grade_evidence` (relevance, coverage, conflicts, missing facts), a `decide` node with abstain/escalate, and a citation verifier that drops or flags unsupported claims.  
**Deliverable:** agentic runs abstain or escalate when the corpus does not cover the case; the UI shows confidence, missing info and an escalate banner  
**Done when:**
- [ ] Out-of-scope cases abstain instead of guessing
- [ ] Unsupported claims are removed or flagged by the verifier
- [ ] UI shows confidence, missing info and the escalate banner

**Files:** `rag/agents/` (grade, decide, verify nodes), `demo/app.py`

### Step 7: Final evaluation and polish
**Build:** Run A/B/C on the golden set (C three times). Write the results table and an honest analysis in `eval/results/REPORT.md`. Add an architecture diagram, update the README, and write a demo script (5-minute walkthrough with 3 sample grievances: answerable, partial, out-of-scope).  
**Deliverable:** `eval/results/REPORT.md` and a README with the demo script  
**Done when:**
- [ ] A, B, C compared on the same set; C run 3 times; spread reported
- [ ] `REPORT.md` includes an honest analysis, even if C does not win
- [ ] README has the architecture diagram and the 5-minute demo script

**Files:** `eval/results/REPORT.md`, `README.md`, `docs/`

**Deferred (after the demo):** Celery ingestion, Redis cache, rate limiting, Docker deployment, Neo4j/Elasticsearch, reranker tuning, document versioning and `as_of` queries, wiring into the Phase 1 auth/multi-user backend.

## 7. Documents to collect

**Rules:** collect documents by hand in a browser; automated fetching only from a site whose terms explicitly allow it (none are assumed to); check each site's terms first; confirm the Seller Agreement PDF is the public version; keep raw files out of Git (`data/corpus/` is gitignored); record every URL, retrieval date and version in `SOURCES.md`; public documents only. No internal SOPs, review criteria, tickets or real seller data, even paraphrased. All links below are unverified: confirm each one exists and allows reuse before you rely on it.

**Must-have (5-6 documents is enough for the demo):**

Source: Walmart Marketplace Learn guides (marketplacelearn.walmart.com/guides) must be **saved by hand in a browser** (Save as PDF / Save page as). The site's Terms of Use prohibit tools, agents and scripts from navigating or searching the site, and limit content to personal, non-commercial use. So: no scraping or automated fetching, and raw copies stay local, are never committed, and are never shared. Record each one in `SOURCES.md`.

| # | Document | Why it matters |
|---|---|---|
| 1 | Walmart Marketplace Seller Agreement (PDF) | Core rules; suspension/termination clauses; cross-references |
| 2 | Marketplace Terms of Use (PDF) | General terms; overlaps with the agreement (conflict testing) |
| 3 | Appeal an account suspension (Seller Help) | Appeal steps and deadlines |
| 4 | WFS seller suspension and termination | Second suspension source; compare with #3 |
| 5 | Prohibited products policy pages (pick 2-3: product claims, resold products, home goods) | Listing-removal grievances |
| 6 | WFS fees | Fee-dispute grievances (tables, amounts) |

**Nice to have (add if easily accessible):** Seller Performance Standards; Returns/refund policy for Marketplace sellers; Intellectual property / Brand Portal claims policy; Referral fee (commission) schedule; Prohibited seller activities or trust and safety policy; Shipping/delivery requirements.

**Fallback if you cannot access or reuse real documents: synthetic corpus**
- Create 5-6 documents for a fictional "Acme Marketplace": seller agreement (numbered sections with cross-references), appeals policy (with deadlines), fee schedule (tables), prohibited products policy, performance standards, suspension policy.
- Use the same structure and style as real policies.
- Plant deliberate challenges: a cross-reference, a conflict between two documents, a term defined in one document and used in another, a gap that no document covers.
- **Never fabricate "updated versions" of real Walmart documents.**

**Recommended mix:** 4-6 real public documents + the synthetic Acme agreement. A larger synthetic-only shareable demo set is optional and can come later.

## 8. Tech stack

Python 3.12, uv, LangGraph, PyMuPDF, Qdrant (embedded), `rank_bm25`, local BGE embeddings (`BAAI/bge-small-en-v1.5` first; `bge-base-en-v1.5` as an experiment) and a local LLM via Ollama, each behind a provider interface (`EMBEDDING_PROVIDER=local|openai`, `LLM_PROVIDER=ollama|openai`, default local/ollama; OpenAI is optional and only for the synthetic corpus). All real-corpus processing is local, so no corpus text leaves the machine. Langfuse or JSON trace logs, pytest and Ruff (already configured). Streamlit for the demo UI. Pin versions and read current docs before each step. Any optional OpenAI key lives in `.env` only.

## 9. Definition of done

- [ ] Documents ingested with version metadata; `SOURCES.md` complete
- [ ] Golden set of 25+ cases with metrics and baseline numbers
- [ ] A, B, C compared on the same set; C run 3 times
- [ ] Agent abstains correctly on out-of-scope cases
- [ ] Every answer shows clause-level citations and a step trace
- [ ] README with architecture, results and honest limitations

## 10. Risks

| Risk | Mitigation |
|---|---|
| Small corpus hides differences between A/B/C | Size the golden set so gaps show; report "no difference" honestly |
| Hand labelling takes longer than expected | Start in Step 4; draft with an LLM, correct by hand |
| Local model quality/speed on a laptop | Start with a small instruct model via Ollama, cache all LLM calls, keep temperature 0; optional OpenAI for synthetic-only runs |
| Agent non-determinism | Temperature 0; 3 runs; report spread |
| Corpus reuse or employer-policy concerns | Hand-saved in a browser, personal use only, gitignored, never shared; public only; check your outside-activities policy; synthetic fallback |
| Library churn (LangGraph, PyMuPDF) | Pin versions; read current docs first |
