# Seller Grievance Agentic RAG: POC Plan

> **Status:** planning. Supersedes the earlier analytics plan (still in Git history).
> **Approach:** RAG quality first. Scripts and notebooks before web server and workers.
> **Disclaimer:** POC built on public seller-policy documents. Decision support only. Not legal advice. Not affiliated with or endorsed by Walmart.

## 1. Goal

Given a seller's grievance (suspension, fee dispute, removed listing, prohibited product), the system:
1. finds the applicable policy clauses across several documents,
2. checks the evidence (gaps, conflicts),
3. drafts a response with a citation on every claim,
4. **abstains, or hands the case to a human when confidence is low at any stage or overall**.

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
| **C: Agentic RAG** | Classify then route, retrieval within routed documents, evidence grading, per-stage confidence gates, overall confidence check, human handoff, citation verification |

All three run on the same golden set. Version C runs 3 times per case because agent decisions vary.

## 4. How it works (implementation design)

### 4.1 Ingestion (synchronous script)
- Parse PDF/HTML with PyMuPDF plus a custom cleaner (strip web-page chrome, rebuild tables by column position). Keep headings and numbering.
- **Clause-aware chunking:** one chunk per clause or sub-section, with the section path preserved. Long clauses are split with overlap. Each chunk keeps a `parent_id` (its section).
- **Embeddings are local BGE** (`BAAI/bge-small-en-v1.5` first; `bge-base-en-v1.5` as an experiment, compared on the golden set), run with `fastembed` (ONNX, no PyTorch). They sit behind a provider interface (`EMBEDDING_PROVIDER=local|openai`, default `local`). OpenAI is optional and only for the synthetic corpus. All real-corpus processing is local, so no corpus text leaves the machine. Cache embeddings on disk keyed by chunk hash.
- Store vectors in embedded Qdrant (`QdrantClient(path="data/qdrant")`, no Docker). BM25 uses `rank_bm25`; its index and the chunk metadata live in local files.

**Chunk metadata:** `chunk_id, doc_id, doc_title, doc_type (guide|policy|fee_schedule|terms|agreement), source_url, version, last_updated, effective_date, section_path, clause_ref, parent_id, text`, plus `scope, page_start, page_end, kind (clause|faq|table_row|text), token_count, content_hash, boilerplate, weight, dedup_group`.

**Chunk spec:**
- Unit: one chunk per clause/sub-section, one per FAQ question+answer pair, one per table row.
- Size: max about 350 tokens (approximate token count, configurable). A long clause is split at sentence boundaries with about 50 tokens of overlap. Tiny adjacent paragraphs under the same heading are merged (min about 40 tokens).
- `embed_text` = "Document title > section path" + newline + text, so a chunk stands alone.
- Table rows are rendered as `[column header | value] item` (e.g. `[Firearms | Allowed] cleaning kits`). Fee rows keep their rate type and category.
- Boilerplate paragraphs that repeat in 3+ documents (from `rag.corpus` dedup) are kept but flagged `boilerplate=true` with `weight=0.5` and a `dedup_group` id, so retrieval can collapse duplicates.
- Chunk ids are deterministic (stable across re-ingest).
- Chunks are cached as JSONL under `data/cache/chunks/` (gitignored).

### 4.2 Policy changes
- Re-ingesting a changed document **replaces the old copy**.
- Chunk metadata keeps `version`, `last_updated` and `effective_date` as passive fields. Citations show doc, clause and the "last updated" date (informational).
- No version selection and no historical answers. Versioned retrieval (keeping old versions, `as_of` queries) is a possible future extension.
- Optional later: a watcher that flags changed source pages. It notifies only. It never acts.

### 4.3 Retrieval
- Dense search (Qdrant) + BM25 (`rank_bm25`), fused with RRF (k=60).
- Metadata filters: `doc_type`, `scope`.
- **Corpus mixing:** the synthetic Acme documents and the real documents are never searched together in one query. The `scope` filter defaults to `real`; the demo has a `synthetic` mode. A query never returns Acme clauses as Walmart policy.
- Parent expansion: return the parent section for context when a clause is too short.
- Cross-encoder reranker: a local model, run via the same runtime as the embeddings (`fastembed`). **Required for Version C** (c2 needs its calibrated score), optional for Version B. Model tuning is deferred.
- Optional, deferred: LLM query expansion (multi-query / HyDE) using the FAST model, run only when retrieval confidence is low. It adds an LLM call (about 2-4 s) per query, so the current approach is deterministic: synonym rules (`rag/retrieval/synonyms.toml`) and sibling expansion of numbered step sequences.

### 4.4 Pipeline (LangGraph) with confidence gates
Version C is a **gated pipeline**, not a free-running agent: classify first, route retrieval to the documents relevant for that issue type, then retrieve, grade, draft and verify. A confidence score is computed at every stage. If any stage is below the step threshold, or the overall score is below the overall standard, a human takes over (details in section 4.5).

**Flow:** `classify` -> GATE 1 -> `route` (document set by issue type) -> `decompose` -> `retrieve` loop (tools allowed here; max 3 rounds; token cap; temperature 0) -> `grade_evidence` -> GATE 2 -> `draft` -> `verify` claims -> GATE 3 -> OVERALL CHECK -> deliver, or HUMAN HANDOFF from any gate.

```mermaid
flowchart TD
    Q["Grievance"] --> C["classify"]
    C --> G1{"GATE 1: c1 >= 0.9?"}
    G1 -- no --> H["HUMAN HANDOFF"]
    G1 -- yes --> R["route: document set by issue type"]
    R --> D["decompose"]
    D --> RT["retrieve loop (max 3 rounds)"]
    RT --> GE["grade_evidence"]
    GE --> G2{"GATE 2: c2 >= 0.9?"}
    G2 -- no --> H
    G2 -- yes --> DR["draft"]
    DR --> V["verify claims"]
    V --> G3{"GATE 3: c3 >= 0.9?"}
    G3 -- no --> H
    G3 -- yes --> OC{"OVERALL: C >= TAU_OVERALL?"}
    OC -- no --> H
    OC -- yes --> OUT["Deliver answer with citations"]
```

**State:** `case_text, classification, sub_questions, evidence[], conflicts[], missing_info[], iteration, decision, draft, citations[], confidence{c1,c2,c3,overall}, flags, handoff, trace[]` (in memory, not stored).

**Nodes:**
1. `classify`: issue type from the taxonomy below, plus urgency, plus the **disambiguating attributes** that change which process applies: `fulfilment_type` (`seller_fulfilled|wfs|unknown`), `action_level` (`listing|account|unknown`) and `account_status` (`suppression|pause|suspension|termination|unknown`). Only facts the seller stated are used; nothing is assumed. An attribute that is `unknown` and changes the process lowers c1 or is added to `missing_info`, and `route` uses the known attributes to narrow the document set. Output feeds GATE 1.
2. `route`: maps the issue type to the document families that are searched (table below). Retrieval is filtered to them.
3. `decompose`: 1-4 sub-questions (applicable rule, deadline, process, required evidence).
4. `retrieve` (tool loop, only inside the routed documents; a second search is allowed when a sub-question has a gap; max 3 rounds).
5. `grade_evidence`: per sub-question relevance, coverage, conflicts between documents, missing facts from the seller. Output feeds GATE 2.
6. `draft`: response with steps, deadlines and a citation per claim.
7. `verify`: check every claim against its cited clause. Unsupported claims are removed or flagged. Output feeds GATE 3.
8. `decide`: applies the gates and the overall check (section 4.5); delivers or builds the handoff package.

**Issue taxonomy and routing** (issue type -> document families searched):

| Issue type | Document families searched |
|---|---|
| `suspension_termination` | Suppression policy, performance standards, agreement, Terms of Use, account-appeal guide |
| `appeal` | Account-appeal guide, dispute-decision appeal guide, suppression policy, WFS returns/disputes guide |
| `performance_standards` | Performance standards, suppression policy, returns policy |
| `prohibited_products` | Prohibited-products overview + category policies |
| `fees` | Referral fee schedule, WFS fees, returns/reimbursement docs |
| `returns_disputes` | Seller-fulfilled returns, dispute a customer return, WFS returns/reimbursement/overview, appeal-a-dispute-decision |
| `other` | None: always goes to a human |

**Routing config:** the issue-type -> document-family map lives in `rag/agents/routing.yaml` (data, not code), keyed on `doc_family` from the corpus manifest.

**Agreement coverage:** the real Seller Agreement is not in the corpus (marked confidential, removed). Agreement-clause questions are answerable only on the synthetic Acme agreement; on real queries the system must say "not covered".

**Trap:** the dispute-decision appeal (once, within 30 days) is **not** the account appeal. The classifier prompt and the golden set must separate them.

**Tools:**
- `search_documents(query, doc_type?, scope?)`
- `open_document(doc_id, section?)`
- `find_in_document(doc_id, term)`
- `get_clause(doc_id, clause_ref)`: follows "see Section X" cross-references
- `calculate(expression)`: safe arithmetic (numbers and `+ - * / ( )` only, no code execution) for fees and limits. The answer states the inputs, the formula and the result, and every input is quoted from a source. Used by the `retrieve`/`draft` step; the LLM never does the arithmetic itself.

**Guards:** max 3 retrieval iterations, token cap per case, temperature 0, prompts stored as versioned files in `rag/agents/prompts/`.

**Output (JSON):** `classification, applicable_clauses[], answer, steps[], citations[], missing_info[], conflicts[], confidence{c1,c2,c3,overall}, handoff (bool), handoff_package, trace`.

### 4.5 Confidence and human handoff
**Stage scores** are in [0,1] and computed from measurable signals, **not** the LLM's self-reported confidence (it is uncalibrated):
- **c1 classification** = `0.5*p_top + 0.5*agreement`. `agreement` is the share of K=5 SAMPLED runs (temperature 0.7, LLM cache bypassed for these samples) voting for the top class; the final label comes from one temperature-0 run (temperature-0 repeats are identical, so they would always agree). `p_top` is the probability of the top class from token log-probs, only if the Ollama model/version returns them; otherwise `c1 = agreement` (a vote share is not averaged with itself). K is configurable (default 5, may drop to 3 on a slow laptop); the K samples add latency to every case. If the top-two margin (`p_top - p_second`) < 0.2 then `c1 = min(c1, 0.89)`. Class `other` gives `c1 = 0`.
- **c2 retrieval** = `min over sub-questions q of s_q`, where `s_q = coverage_q x relevance_q`. `relevance_q` is the calibrated score of the best chunk from the local cross-encoder reranker (logistic fit on the dev half of the golden set, see 4.6). `coverage_q` is the fraction of required facets of the sub-question supported by retrieved chunks (judge score 0..1). If two documents conflict on a point and the precedence rules do not resolve it, `c2 = min(c2, 0.5)`.
- **c3 answer** = `(supported_claims / total_claims) x (claims_with_citation / total_claims)`. `supported_claims` counts a claim only if it has a valid citation AND a verified quote AND passes an **entailment check by an LLM judge**: the claim must follow from the quote and apply to the seller's stated facts (no assumed facts, not stronger or more specific than the quote). Quote verification alone is not enough: real runs produced verified quotes with an invented cause (a claim that an account was terminated, backed by a quote that only said termination may happen). Any unsupported claim caps c3 at 0.89 (forces a human). A required fact answered "not covered" counts as supported if the corpus truly lacks it.

**Overall confidence:** `C = c1^w1 * c2^w2 * c3^w3`, default `w1 = w2 = w3 = 1`. The stages are chained, so the answer is only as reliable as the product of its stages. Weights can be raised later for stages found to matter more.

| c1 = c2 = c3 | Overall C |
|---|---|
| 0.90 | 0.729 |
| 0.95 | 0.857 |
| 0.97 | 0.913 |

If every stage is exactly at the 0.9 step threshold, C = 0.729. So the overall threshold only has an effect between 0.729 and 1.0; a value at or below 0.729 is redundant with the step gates.

**Decision rule:** auto-answer only if `min(c1,c2,c3) >= THETA_STEP` **and** `C >= TAU_OVERALL` **and** no hard-fail flag (class `other`, unresolved conflict, unsupported claim, missing mandatory citation). Otherwise HUMAN HANDOFF.
- `THETA_STEP` = 0.9.
- `TAU_OVERALL = 0.85` (initial default, config value; owner chose it). Re-check with `python -m eval.sweep` and adjust: lower toward 0.80 if more than about 50% of golden cases escalate, raise toward 0.88-0.90 if auto-answered accuracy is under about 95%. Also sweep `THETA_STEP`. Fit and pick on the dev half only (section 4.6).
- Both, and the weights, live in config (`THETA_STEP`, `TAU_OVERALL`, `W1..W3`), not in code constants.

**Handoff package:** case text, issue type + c1, documents routed, retrieved clauses with scores, c2, draft (if any) + c3, overall C, which gate failed with a reason code, and the full trace. Reason codes: `LOW_CLASSIFICATION`, `LOW_RETRIEVAL`, `UNSUPPORTED_ANSWER`, `LOW_OVERALL`, `CONFLICT`, `OUT_OF_SCOPE`. The UI shows a "needs human review" state; no answer is shown as final.

**Calibration:** the scores are heuristics. Calibrate on the dev half of the golden set (reliability table, expected calibration error) and tune `THETA_STEP` / `TAU_OVERALL` with a threshold sweep that reports auto-answer rate (coverage) vs accuracy of auto-answered cases. The owner picks the operating point.

### 4.6 Evaluation (first-class)
**Golden set (~32 synthetic grievances, drafted from the corpus and reviewed by you):**
- ~15 answerable, ~4 multi-clause, ~6 partial (missing seller facts), ~5 out-of-scope, ~2 conflict cases.
- Each case has: `expected_issue_type`, expected clauses, expected outcome (answer / partial / abstain / human), notes.

**Dev/test split:** the set is small (~32) and would serve evaluation, reranker calibration and the sweep. To avoid leakage, split it into dev (about half; used to fit the reranker calibration and pick `THETA_STEP` / `TAU_OVERALL`) and test (used only for the final report), or use 2-fold cross-validation. Sweep numbers on the dev half are optimistic, and `REPORT.md` must say so.

**Metrics:** Recall@5, MRR, citation precision and recall (section level), abstention accuracy, faithfulness (LLM judge, spot-checked by hand), latency, tokens and cost per case. Added for the gated pipeline:
- classification accuracy
- routing recall (expected clauses inside the routed documents)
- escalation rate
- accuracy of auto-answered cases
- escalation precision (share of escalated cases that truly needed a human)
- calibration (ECE)
- the threshold sweep table (auto-answer rate vs accuracy per threshold pair)

**Output:** a results table of A vs B vs C, plus an honest write-up even if C does not win.

## 5. Repo layout

```
rag/            pure Python, no FastAPI imports
  parsing/ chunking/ embedding/ retrieval/ generation/ agents/
eval/           golden set, metrics, run results
demo/           Streamlit demo UI
experiments/    one script or notebook per experiment
data/corpus/real/       GITIGNORED real documents
data/corpus/synthetic/  committed (Acme documents)
data/cache/             GITIGNORED generated (chunks, embeddings)
data/qdrant/            GITIGNORED vector store
SOURCES.md      committed: URL, retrieval date, version for every document
app/            existing Phase 1 backend (untouched until the demo wrapper)
```

## 6. Implementation steps (demo-first)

Each step ends with something runnable. Steps 1-3 give a working demo; the rest make it good and measurable.

### Step 1: Corpus and index
**Status:** parsing and corpus management done; chunking, embeddings and indexes in progress.  
**Build:** Collect documents (section 7) and write `SOURCES.md`. Parse (PyMuPDF), then clause-aware chunks, then local BGE embeddings (`fastembed`, `BAAI/bge-small-en-v1.5`, disk cache), then embedded Qdrant + BM25 index. Everything runs locally; no corpus text leaves the machine.  
**Note:** parsing is custom (clean chrome + table-aware) because the sources are web print-outs; see `rag/parsing/`.  
**Deliverable:** `uv run python -m rag.ingest`  
**Done when:**
- [ ] Documents are collected and listed in `SOURCES.md`; `data/corpus/real/`, `data/cache/` and `data/qdrant/` are gitignored
- [ ] `SOURCES.md` rows for the real PDFs have URL, retrieval date and terms-check filled in
- [ ] The Terms of Use revision date is confirmed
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
**Build:** BM25 + dense + RRF, `doc_type`/`scope` filters, answers with section-level citations (document title + section path + FAQ question + last-updated date; the clause ref is added where the document has numbered clauses, as in the synthetic Acme agreement; the real documents have none). Answers come from a local LLM via Ollama behind a provider interface (`LLM_PROVIDER=ollama|openai`, default `ollama`; OpenAI is optional and only for the synthetic corpus), with JSON-schema structured output, a checked citation label on every claim, and a disk cache for temperature-0 calls. Model: `qwen2.5:7b` first (verified on an M4 Pro at about 47 tokens/s); a 32B model is optional via config. There are two model slots, `LLM_MODEL_MAIN` (answers) and `LLM_MODEL_FAST` (cheap steps in later stages), the same 7B model for now. Version A (baseline) uses a **separate collection of fixed-size chunks** (about 300 tokens, 50 overlap, structure ignored, collection `chunks_fixed`) with dense top-5; Version B (hybrid) uses the clause-aware chunks with BM25 + dense + RRF, top-6. The two paths are switchable by flag.  
**Deliverable:** `python -m rag.search "q"` and `python -m rag.ask "case text" --mode basic|hybrid`  
**Done when:**
- [ ] `rag.search` prints top clauses with score
- [ ] `rag.ask` returns an answer with a citation (document, section, last updated; clause ref where the document has one) per claim
- [ ] `--mode basic` and `--mode hybrid` give visibly different retrieval

**Files:** `rag/retrieval/`, `rag/generation/`, `rag/chunking/fixed.py`, `rag/ask.py`

### Step 3: Demo UI v0 (MILESTONE: first demoable product)
**Status:** built; agentic mode and confidence panel arrive in Steps 5-6.  
**Build:** Streamlit app: paste a grievance, pick a mode (basic / hybrid / agentic, disabled until step 5), see the answer, cited clauses with last-updated date, and the retrieved chunks. Once confidence fields exist (Steps 5-6), the UI carries them.  
**Deliverable:** `uv run streamlit run demo/app.py`  
**Done when:**
- [ ] A pasted grievance returns an answer with cited clauses and retrieved chunks
- [ ] Mode selector works for basic and hybrid; agentic is shown as disabled
- [ ] Someone else can run the demo from the README commands

**Files:** `demo/app.py`

### Step 4: Golden set and eval harness
**Status:** built (14 seed cases plus local drafts, A vs B harness in `eval/`); the owner still has to review drafts and record the baseline table.
**Build:** LLM-drafted cases from corpus clauses (`eval/generate_cases.py`), plus 10 hand-written cases, then human review into `eval/golden.jsonl` (schema in section 4.6). Mix: answerable ~15, multi-clause ~4, partial ~6, out-of-scope ~5, conflict ~2. Each case also carries an `expected_issue_type` label from the taxonomy in section 4.4. **Seed cases:** the 12 smoke-test questions in `eval/seed_questions.md` are the first golden cases, including their known failure modes: the appeal-deadline trap, fee calculation, out-of-scope tax, a named document that is not in the corpus, listing vs account ambiguity, and WFS vs seller-fulfilled ambiguity. Metrics: Recall@5, MRR, citation precision/recall, abstention accuracy. The harness prints a summary table and writes one aggregate summary file per run to `eval/results/` (metrics only, no per-case traces or raw model outputs); per-case detail is printed only on request with a `--verbose` flag. Once the confidence fields exist (Steps 5-6), the harness records them too.  
**Deliverable:** `python -m eval.run --mode basic|hybrid`, and a baseline A vs B table  
**Done when:**
- [ ] `eval/golden.jsonl` is reviewed by hand and matches the schema
- [ ] Both modes run end to end and print a summary table and write one aggregate summary file per run to `eval/results/` (metrics only, no per-case traces or raw model outputs; per-case detail only with `--verbose`)
- [ ] A vs B baseline table is recorded

**Files:** `eval/generate_cases.py`, `eval/golden.jsonl`, `eval/run.py`, `eval/results/`

### Step 5: Agent v1 (LangGraph)
**Build:** State, nodes `classify` (with c1 from K=5 sampled runs at temperature 0.7 with the cache bypassed, plus token log-probs if the model returns them; the final label is one temperature-0 run; K is configurable), `route` (taxonomy -> document families), `decompose`, `retrieve` (tool loop inside routed documents), `draft`, and a basic GATE 1 (c1 >= `THETA_STEP`, class `other` goes to a human). Tools: `search_documents`, `open_document`, `find_in_document`, `get_clause`. Guards: max 3 iterations, token cap, temperature 0. The LLM is the local Ollama model behind the same `LLM_PROVIDER` interface. Prompts live in `rag/agents/prompts/`. Every step is written to a trace.  
**Deliverable:** `python -m rag.ask "case" --mode agentic`; the UI enables agentic mode with a trace panel and the issue type + c1  
**Done when:**
- [ ] The agent runs end to end and respects the iteration and token caps
- [ ] Retrieval is restricted to the routed documents for the classified issue type
- [ ] Low c1 or class `other` stops the run and hands off to a human
- [ ] The trace shows each node and tool call
- [ ] The UI agentic mode shows answer, citations, issue type + c1 and trace

**Files:** `rag/agents/`, `rag/agents/prompts/`, `demo/app.py`

### Step 6: Reliability
**Status:** reranker + gate: built (bge cross-encoder rerank for hybrid; conservative dense + coverage abstain gate, thresholds just below the lowest answerable value, rerank scores recorded but not gated on; a sufficiency check is future work); see `docs/ask.md` and `docs/evaluation.md`.  
**Build:** `grade_evidence` (relevance, coverage, conflicts, missing facts) with c2 (using the required local cross-encoder reranker, calibrated on the dev half of the golden set), a citation verifier that drops or flags unsupported claims with c3 (valid citation, verified quote and an LLM entailment judge), the `calculate` tool for fee and limit arithmetic, the overall confidence check (`C`, `TAU_OVERALL`), the `decide` node with the handoff package and reason codes, and the threshold sweep.  
**Deliverable:** `python -m eval.sweep`; agentic runs hand the case to a human when any stage or the overall confidence is low; the UI shows confidence per stage, overall C and a "needs human review" banner with the reason  
**Done when:**
- [ ] Out-of-scope cases go to a human instead of guessing
- [ ] Unsupported claims are removed or flagged by the verifier
- [ ] c1, c2, c3 and overall C are computed from measurable signals and logged in the trace
- [ ] Handoff package contains all required fields and a reason code
- [ ] `python -m eval.sweep` prints the auto-answer rate vs accuracy table and the calibration (ECE)
- [ ] UI shows confidence per stage, overall C and the "needs human review" banner with the reason

**Files:** `rag/agents/` (grade, decide, verify nodes), `eval/sweep.py`, `demo/app.py`

### Step 7: Final evaluation and polish
**Build:** Run A/B/C on the golden set (C three times). Write the results table and an honest analysis in `eval/results/REPORT.md`. Add an architecture diagram, update the README, and write a demo script (5-minute walkthrough with 3 sample grievances: answerable, partial, out-of-scope).  
**Deliverable:** `eval/results/REPORT.md` and a README with the demo script  
**Done when:**
- [ ] A, B, C compared on the same set; C run 3 times; spread reported
- [ ] `REPORT.md` includes an honest analysis, even if C does not win
- [ ] README has the architecture diagram and the 5-minute demo script

**Files:** `eval/results/REPORT.md`, `README.md`, `docs/`

**Deferred (after the demo):** LLM query expansion (multi-query / HyDE) using the FAST model, run only when retrieval confidence is low (deferred because it adds an LLM call, about 2-4 s, per query; deterministic synonym rules and sibling expansion are the current approach), Celery ingestion, Redis cache, rate limiting, Docker deployment, Neo4j/Elasticsearch, reranker model tuning, document versioning and `as_of` queries, wiring into the Phase 1 auth/multi-user backend, persistent run/trace storage and observability (Langfuse), per-case result archives.

## 7. Documents to collect

**Rules:** collect documents by hand in a browser; automated fetching only from a site whose terms explicitly allow it (none are assumed to); check each site's terms first; confirm the Seller Agreement PDF is the public version; keep raw files out of Git (`data/corpus/real/` and the generated `data/cache/` and `data/qdrant/` are gitignored; `data/corpus/synthetic/` is committed); record every URL, retrieval date and version in `SOURCES.md`; public documents only. No internal SOPs, review criteria, tickets or real seller data, even paraphrased. All links below are unverified: confirm each one exists and allows reuse before you rely on it.

**Current state:** the corpus holds 25 real Marketplace Learn PDFs (appeal, suspension/suppression, performance standards, returns/WFS, prohibited-products family, fee schedules, Terms of Use) plus the synthetic Acme agreement. The real Seller Agreement was removed (marked confidential). The table below is the original wish-list.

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

Python 3.12, uv, LangGraph, PyMuPDF, Qdrant (embedded), `rank_bm25`, local BGE embeddings (`fastembed`/ONNX, `BAAI/bge-small-en-v1.5` first; `bge-base-en-v1.5` as an experiment), a local cross-encoder reranker (same runtime; required for Version C) and a local LLM via Ollama (`qwen2.5:7b` first; a 32B model optional via config), each behind a provider interface (`EMBEDDING_PROVIDER=local|openai`, `LLM_PROVIDER=ollama|openai`, default local/ollama; OpenAI is optional and only for the synthetic corpus). All real-corpus processing is local, so no corpus text leaves the machine. No persistent trace storage for the POC (traces live in memory and are shown in the UI; Langfuse or stored run logs are a production extension), pytest and Ruff (already configured). Streamlit for the demo UI. Pin versions and read current docs before each step. Any optional OpenAI key lives in `.env` only.

## 9. Definition of done

- [ ] Documents ingested with version metadata; `SOURCES.md` complete
- [ ] Golden set of 25+ cases with metrics and baseline numbers
- [ ] A, B, C compared on the same set; C run 3 times
- [ ] Agent abstains correctly on out-of-scope cases
- [ ] Confidence gates and handoff work end to end; TAU_OVERALL (initial 0.85) validated or adjusted by the sweep
- [ ] Every answer shows section-level citations (clause refs where the document has them) and a step trace
- [ ] README with architecture, results and honest limitations

## 10. Risks

| Risk | Mitigation |
|---|---|
| Small corpus hides differences between A/B/C | Size the golden set so gaps show; report "no difference" honestly |
| Hand labelling takes longer than expected | Start in Step 4; draft with an LLM, correct by hand |
| Local model quality/speed on a laptop | Start with a small instruct model via Ollama, cache all LLM calls, keep temperature 0; optional OpenAI for synthetic-only runs |
| Local-LLM latency (K classification samples + decompose + grade + draft + verify per case) | Cache temperature-0 calls, K configurable, smaller model for classify/verify, measure latency in the first agentic run |
| Agent non-determinism | Temperature 0; 3 runs; report spread |
| Confidence scores are poorly calibrated | Use measurable signals (not self-reported), calibrate on the golden set, tune thresholds by sweep; thresholds are config, not constants |
| Too many escalations | Report auto-answer rate vs accuracy; owner picks operating point |
| Corpus reuse or employer-policy concerns | Hand-saved in a browser, personal use only, gitignored, never shared; public only; check your outside-activities policy; synthetic fallback |
| Library churn (LangGraph, PyMuPDF) | Pin versions; read current docs first |
