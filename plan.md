# Seller Grievance Agentic RAG: POC Plan

> **Status:** planning. Supersedes the earlier analytics plan (still in Git history).
> **Approach:** RAG quality first. Scripts and notebooks before web server and workers.
> **Disclaimer:** POC built on public seller-policy documents. Decision support only. Not legal advice. Not affiliated with or endorsed by Walmart.

## 1. Goal

Given a seller's grievance (suspension, fee dispute, removed listing, prohibited product), the system:
1. finds the applicable policy clauses across several documents,
2. checks the evidence (gaps, conflicts, version changes),
3. drafts a response with a citation on every claim,
4. **abstains or escalates to a human** when the corpus does not cover the case.

**Central question:** does an agentic retrieval flow beat plain RAG on accuracy, citation quality and correct abstention, and at what latency and cost?

**Non-goals (POC):** deciding cases, taking actions for the seller, real seller data, Celery/Redis, Neo4j, multi-user deployment.

## 2. Why agentic RAG (and not a bigger autonomous system)

- Policy change is a data-freshness problem. It is solved by **versioned ingestion**, not by more autonomy.
- A human stays in the loop. The agent drafts and cites. It never acts.
- The agent still earns its place: decomposing a case, following cross-references, comparing versions, grading evidence, deciding when to stop or abstain.

## 3. Three systems compared

| Version | What it does |
|---|---|
| **A: Basic RAG** | Fixed chunks, dense top-5, one-shot answer |
| **B: Hybrid RAG** | Clause-aware chunks, BM25 + dense + RRF, version filter |
| **C: Agentic RAG** | Decomposition, tool loop, evidence grading, abstain/escalate, citation verification |

All three run on the same golden set. Version C runs 3 times per case because agent decisions vary.

## 4. How it works (implementation design)

### 4.1 Ingestion (synchronous script)
- Parse PDF/HTML with Docling. Keep headings and numbering.
- **Clause-aware chunking:** one chunk per clause or sub-section, with the section path preserved. Long clauses are split with overlap. Each chunk keeps a `parent_id` (its section).
- Embed with BGE (local) or OpenAI embeddings. Cache embeddings on disk keyed by chunk hash.
- Store vectors in embedded Qdrant (`QdrantClient(path="data/qdrant")`, no Docker). Store BM25 index and chunk metadata in local files.

**Chunk metadata:** `chunk_id, doc_id, doc_title, doc_type (agreement|policy|fees|appeal), source_url, version, effective_date, section_path, clause_ref, parent_id, text`.

### 4.2 Versioning (policy changes)
- Re-ingesting a changed document adds a **new version**. Old versions are kept.
- Retrieval defaults to the latest version. An `as_of` date can request the version in force at a past date.
- Every citation shows doc, clause, version and effective date.
- Demo: ingest an amendment, ask the same question with old and new `as_of`, show different answers.
- Optional later: a watcher that flags changed source pages. It notifies only. It never acts.

### 4.3 Retrieval
- Dense search (Qdrant) + BM25 (`rank_bm25`), fused with RRF (k=60).
- Metadata filters: `doc_type`, `version`/`as_of`.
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
- `search_documents(query, doc_type?, as_of?)`
- `open_document(doc_id, section?)`
- `find_in_document(doc_id, term)`
- `get_clause(doc_id, clause_ref)`: follows "see Section X" cross-references
- `list_versions(doc_id)`

**Guards:** max 3 retrieval iterations, token cap per case, temperature 0, prompts stored as versioned files in `rag/agents/prompts/`.

**Output (JSON):** `classification, applicable_clauses[], answer, steps[], citations[], missing_info[], conflicts[], confidence, escalate (bool), trace`.

### 4.5 Evaluation (first-class)
**Golden set (25-30 synthetic grievances, written by you):**
- ~15 answerable, ~6 partial (missing seller facts), ~5 out-of-scope, ~3 version-change cases.
- Each case has: expected clauses, expected outcome (answer / partial / abstain), notes.

**Metrics:** Recall@5, MRR, citation precision and recall (clause level), abstention accuracy, faithfulness (LLM judge, spot-checked by hand), latency, tokens and cost per case.

**Output:** a results table of A vs B vs C, plus an honest write-up even if C does not win.

## 5. Repo layout

```
rag/            pure Python, no FastAPI imports
  parsing/ chunking/ embedding/ retrieval/ generation/ agents/
eval/           golden set, metrics, run results
experiments/    one script or notebook per week
data/corpus/    GITIGNORED raw documents
data/qdrant/    GITIGNORED vector store
SOURCES.md      committed: URL, retrieval date, version for every document
app/            existing Phase 1 backend (untouched until the demo wrapper)
```

## 6. Four-week plan (10-12 hrs/week)

- [ ] **Week 1: Corpus and hybrid retrieval**
  - [ ] Collect documents (section 7), write `SOURCES.md`, gitignore `data/`
  - [ ] Parse and clause-chunk; inspect chunks by hand
  - [ ] Embeddings + embedded Qdrant + BM25 + RRF
  - [ ] CLI: `python -m rag.search "question"` prints top clauses with version and score
- [ ] **Week 2: Golden set and baseline**
  - [ ] Write 25-30 synthetic grievances with expected clauses
  - [ ] Implement metrics; run Version A and Version B
  - [ ] Record baseline numbers in `eval/results/`
- [ ] **Week 3: Agent**
  - [ ] LangGraph graph, tools, evidence grading, abstain/escalate, drafting
  - [ ] Citation verification
  - [ ] Trace log of every step
- [ ] **Week 4: Compare and demo**
  - [ ] Run A/B/C (C three times), write results table and analysis
  - [ ] Versioning demo with an amendment document
  - [ ] Small Streamlit (or FastAPI + HTML) demo: case input, answer, sources, step trace
  - [ ] Final README with architecture diagram and results

**Deferred (after the demo):** Celery ingestion, Redis cache, rate limiting, Docker deployment, Neo4j/Elasticsearch, reranker tuning, wiring into the Phase 1 auth/multi-user backend.

## 7. Documents to collect

**Rules:** download by hand (no crawler); check each site's terms first; confirm the Seller Agreement PDF is the public version; keep raw files out of Git (`data/corpus/` is gitignored); record every URL, retrieval date and version in `SOURCES.md`; public documents only. No internal SOPs, review criteria, tickets or real seller data, even paraphrased. All links below are unverified: confirm each one exists and allows reuse before you rely on it.

**Must-have (5-6 documents is enough for the demo):**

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
- Write v2 of the appeals policy and fee schedule (changed deadlines or amounts) for the versioning demo.
- **Never fabricate "updated versions" of real Walmart documents.** For the real corpus, simulate change with a clearly labelled synthetic amendment document.

**Recommended mix:** 4-6 real public documents + 2-3 synthetic documents (an amendment and a v2 policy) for versioning.

## 8. Tech stack

Python 3.12, uv, LangGraph, Docling, Qdrant (embedded), `rank_bm25`, BGE or OpenAI embeddings, OpenAI (or Ollama) for the LLM, Langfuse or JSON trace logs, pytest and Ruff (already configured). Streamlit for the demo UI. Pin versions and read current docs before each week. LLM keys live in `.env` only.

## 9. Definition of done

- [ ] Documents ingested with version metadata; `SOURCES.md` complete
- [ ] Golden set of 25+ cases with metrics and baseline numbers
- [ ] A, B, C compared on the same set; C run 3 times
- [ ] Versioning demo works (old and new `as_of` give different, cited answers)
- [ ] Agent abstains correctly on out-of-scope cases
- [ ] Every answer shows clause-level citations and a step trace
- [ ] README with architecture, results and honest limitations

## 10. Risks

| Risk | Mitigation |
|---|---|
| Small corpus hides differences between A/B/C | Size the golden set so gaps show; report "no difference" honestly |
| Hand labelling takes longer than expected | Start in Week 1; draft with an LLM, correct by hand |
| LLM cost | Disk cache for embeddings and LLM calls; budget cap per eval run |
| Agent non-determinism | Temperature 0; 3 runs; report spread |
| Corpus reuse or employer-policy concerns | Manual download, gitignored, public only; check your outside-activities policy; synthetic fallback |
| Library churn (LangGraph, Docling) | Pin versions; read current docs first |
