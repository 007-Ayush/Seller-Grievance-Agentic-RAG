# Step 5: Agent v1 (LangGraph): Design Walkthrough

Change log: 2026-12-31 added class selling_requirements (dev cases about selling privileges and terms of use had no class and would have been handed to a human).

> **Status:** design for review. No Step 5 code exists yet (`rag/agents/` is empty, `langgraph` is not installed).
> **Why this file looks different:** the previous full plan (goal, corpus, chunking, confidence maths, eval, all steps) is archived at `docs/archive/plan-full-before-step5.md`. This document covers **only Step 5**, written as a learning walkthrough. We will fold it back into a full plan later.
> **Disclaimer:** POC built on public seller-policy documents. Decision support only. Not legal advice.

## 0. How we work (learning contract)

We build **one node at a time**. For every node the cycle is:

1. **Read** the node's section here (what, why, inputs/outputs, the LangGraph idea it teaches).
2. **Answer the checkpoint question** at the end of the section, in your own words. If you cannot, we talk before coding.
3. **Implement** with tests that need no LLM and no Ollama (fake providers).
4. **Run it yourself** with the one command given in the section and look at the trace.
5. **Commit** (you run git; agents never do).

Rules that stay in force: LLM evaluation runs are done by you, never by an agent. Tuning happens on **dev only**. The `holdout2` split stays unseen until the final run in Step 7. No real corpus text in committed files.

## 1. Where we start

**What exists and is reused by Step 5**

| Building block | Where | What Step 5 reuses it for |
|---|---|---|
| Hybrid retrieval (dense + BM25 + RRF), bge reranker, sibling steps, synonyms | `rag/retrieval/search.py`, `rag/pipeline.py` | The `search_documents` tool |
| Hard relevance floor and confidence gate | `rag/floor.py`, `rag/gate.py` | Cheap pre-check, and the "is this evidence good enough" test inside the loop |
| Answer generation, prompts `answer_v6` / `answer_v7`, quote verifier, sufficiency verdict | `rag/generation/` | The `draft` node |
| LLM provider interface and cache | `rag/generation/llm.py` | Every LLM call in every node |
| Corpus manifest with `doc_family` per document | `rag/corpus/manifest.py` | Routing key |
| Golden set (dev, test, holdout, holdout2), eval runner, metrics, probes | `eval/` | Measuring Step 5 |

**Baseline to beat (system B, hybrid, `answer_v6`)**

| Metric | Dev | Holdout (first run) |
|---|---|---|
| Doc recall@5 / doc MRR | 98.3% / 0.983 | 96.9% / 0.922 |
| Doc citation precision (cited chunks from the right document) | 83.2% | 80.5% |
| Section citation precision | 53.2% | 52.6% |
| Quote verified | 97.5% | 94.6% |
| Latency (mean, per answer) | 13.8 s | 15.3 s |

The weak number is **citation precision: roughly one cited chunk in five comes from the wrong document**. Routing by issue type is the planned fix, and it is the main thing Step 5 must prove or disprove.

## 2. What Step 5 delivers, and what it does not

**The question Step 5 answers:** *Does classifying the grievance and routing retrieval to the right document families raise citation precision without losing recall, and does classification catch cases that should go to a human?*

**Hypotheses (measured on dev only)**

| Id | Hypothesis | Success criterion |
|---|---|---|
| H1 | Routing alone helps | With the **correct** issue type (oracle), doc precision@context rises by at least 5 points versus unrouted hybrid, and no case loses document recall@context |
| H2 | The classifier is good enough | Classification accuracy on reviewed dev labels is at least 80%, and mean c1 of correct predictions is clearly above mean c1 of wrong ones |
| H3 | It is affordable | p90 latency of a full agentic run at most 45 s with K=3 classification samples |

**Delivers:** `classify` (with c1), basic GATE 1, `route`, `decompose`, a bounded `retrieve` loop with tools, `draft`, `handoff`, a trace, `python -m rag.ask --mode agentic`, the UI agentic mode with trace panel, and `eval.run --mode agentic` (system C) on dev.

**Does not deliver (Step 6):** `grade_evidence` and c2, the entailment-checking verifier and c3, overall confidence C and `TAU_OVERALL`, the `decide` node, the `calculate` tool, `eval.sweep`. Step 5 leaves clearly marked seams for them.

## 3. LangGraph in ten minutes

**Mental model:** a *state* dictionary flows through *functions* (nodes). *Edges* say what runs next. A *conditional edge* is an if-statement that returns the name of the next node. A *loop* is an edge that points backwards. That is all of it.

| Concept | Meaning | Where we use it |
|---|---|---|
| `State` | A typed dict that every node reads and updates | `AgentState` (section 5) |
| Node | A function `state -> partial update` (returns only the fields it changes) | One per box in the graph |
| Reducer | Rule for merging updates into a field (for example "append to this list") | `trace` and `evidence` are append-only |
| Edge | Fixed "after A run B" | `route -> decompose` |
| Conditional edge | Function returns a label, a map turns it into the next node | GATE 1, the retrieve loop, the final handoff check |
| `START` / `END` | Entry and exit | Every path ends at `END`, including handoffs |
| `compile()` | Freezes the graph into a runnable object | `build_graph()` |
| `invoke` / `stream` | Run to the end, or yield one event per node as it finishes | CLI uses `invoke`, the UI uses `stream` for the live timeline |
| `recursion_limit` | Hard stop on graph steps | Safety net behind our own iteration cap |

Illustrative shape only (not final code):

```python
class AgentState(TypedDict):
    case_text: str
    trace: Annotated[list[TraceEvent], operator.add]   # reducer: append

def route(state: AgentState) -> dict:                  # node: returns only what it changes
    return {"route": families_for(state["classification"].issue_type)}

graph = StateGraph(AgentState)
graph.add_node("route", route)
graph.add_conditional_edges("classify", gate1, {"go": "route", "stop": "handoff"})
app = graph.compile()
```

**Design rule: nodes are thin.** Real logic lives in plain functions under `rag/agents/` that take plain arguments and can be tested without LangGraph. The node only reads the state, calls the function and returns the update. This keeps tests fast and means the graph is replaceable.

**Before coding:** read the documentation of the version we pin (the old plan says "pin versions; read current docs first"). LangGraph's API moves between releases.

## 4. Design decisions

| Id | Decision | Why | Alternative | Revisit when |
|---|---|---|---|---|
| D1 | A **fixed gated pipeline** with exactly one loop (retrieve), not a free-running agent | Predictable, testable, cheap on a local model | ReAct agent that chooses every step | After Step 7, if C loses to B for lack of flexibility |
| D2 | **Reuse** retrieval, floor, gate, generation and verifier; the agent adds only classify, route, decompose and the loop | Step 5 should isolate the value of routing and looping | Rewrite retrieval inside the agent | Never for the POC |
| D3 | Add a **`precheck` node** (hard floor on the raw case text) before `classify` | An unrelated question should not cost K+1 LLM calls. This **deviates from the old plan**, which started at classify | Classify first and let class `other` catch it | If floor and classifier disagree often |
| D4 | **K=3** classification samples by default (configurable up to 5) | Each sample adds latency; K=3 gives vote shares 0, 1/3, 2/3, 1 | K=5 as in the old plan | When we see the c1 distribution |
| D5 | GATE 1 starts in **shadow mode** (`GATE1_ENFORCE=false`: log and show, do not stop) except for class `other`, which always stops | c1 is uncalibrated until we have data | Enforce 0.9 from day one | After E2 (section 11) |
| D6 | **Routing is data** (`rag/agents/routing.yaml`, keyed on `doc_family`) | Editable without code; testable; reviewable by you | Hard-coded dict | Never |
| D7 | **Misrouting protection:** if the routed search gives weak evidence, the next round **widens to all families** and the trace says so | A wrong classification must not make the answer impossible | Hard restriction | If widening fires on more than about 25% of cases |
| D8 | The retrieve loop is a **deterministic ladder**, not an LLM choosing tools | Small local models are unreliable at free tool choice | LLM `next_action` call (kept as stretch goal S5b) | After the ladder works and we can compare |
| D9 | `draft` **reuses** `generate_answer` (prompt per config) on the merged evidence | Keeps quote verification and the sufficiency verdict; Step 6 adds entailment | New drafting prompt | Step 6 |
| D10 | The trace stores **ids, scores, timings and decisions, never chunk text** | Privacy: traces can be shared; UI looks up text by chunk id | Store everything | Never |

## 5. The state

| Field | Type | Written by | Notes |
|---|---|---|---|
| `case_text` | str | input | The grievance as typed |
| `scope` | `real` / `synthetic` | input | Synthetic Acme documents are never mixed with real ones |
| `precheck` | `{blocked, reason, dense_top1}` | `precheck` | From the existing floor |
| `classification` | `{issue_type, fulfilment_type, action_level, account_status, urgency, votes}` | `classify` | Attributes are `unknown` unless the seller stated them |
| `confidence` | `{c1}` (c2, c3, overall arrive in Step 6) | `classify` | See section 8, S2 |
| `route` | `{families[], widened: bool}` | `route`, `retrieve` | `widened` is set when the ladder widens |
| `sub_questions` | list of `{id, text, facet}` | `decompose` | 1 to 4 items; facet is rule, deadline, process or evidence |
| `evidence` | list of `{chunk_id, sub_question_id, scores, round}` (append-only) | `retrieve` | No text; text is looked up by id |
| `evidence_ok` | map sub-question id to bool | `retrieve` | From existing floor/gate signals, no LLM |
| `iteration` | int | `retrieve` | Capped at 3 |
| `missing_info` | list of str | `classify`, `draft` | Facts the seller did not state |
| `draft` | answer object (claims, quotes, sufficiency) | `draft` | From the existing generator |
| `decision` | `deliver` / `handoff` | last node | |
| `handoff` | `{reason_code, package}` or null | `handoff` | Reason codes in section 8, S6 |
| `flags` | list of str | any | For example `route_widened`, `gate1_shadow_fail` |
| `trace` | list of events (append-only) | every node | Section 10 |
| `budget` | `{tokens_used, wall_s}` | every node | Token and time cap guards |

## 6. The graph

```mermaid
flowchart TD
    Q["Grievance"] --> P["precheck: relevance floor"]
    P -- "unrelated" --> H["handoff"]
    P -- "ok" --> C["classify (K+1 LLM calls) -> c1"]
    C --> G1{"GATE 1: class other, or c1 low (if enforced)"}
    G1 -- "stop" --> H
    G1 -- "go" --> R["route: issue type -> document families"]
    R --> D["decompose: 1 to 4 sub-questions"]
    D --> RT["retrieve round (tools)"]
    RT --> E{"evidence ok for every sub-question?"}
    E -- "gap and rounds left" --> RT
    E -- "ok" --> DR["draft + quote verification"]
    E -- "gap and cap reached" --> H
    DR --> S{"sufficiency verdict = no?"}
    S -- "yes" --> H
    S -- "no" --> OUT["deliver answer with citations"]
    H --> END1(["END"])
    OUT --> END1
    DR -.-> STEP6["Step 6: grade_evidence, verify, GATE 2/3, overall C, decide"]
```

**Edge conditions (the only branching in the system)**

| After | Condition | Goes to |
|---|---|---|
| `precheck` | floor blocked | `handoff` (reason `OUT_OF_SCOPE`) |
| `classify` | class `other`, or (c1 below `THETA_STEP` and `GATE1_ENFORCE`) | `handoff` (reason `LOW_CLASSIFICATION`, or `OUT_OF_SCOPE` for `other`) |
| `retrieve` | every sub-question has `evidence_ok` | `draft` |
| `retrieve` | a gap remains and `iteration < 3` and budget left | `retrieve` (next rung of the ladder) |
| `retrieve` | a gap remains and the cap or budget is reached | `handoff` (reason `LOW_RETRIEVAL`) |
| `draft` | sufficiency verdict `no` | `handoff` (reason `OUT_OF_SCOPE`) |
| `draft` | otherwise | deliver |

## 7. Routing data

`rag/agents/routing.yaml` maps an issue type to the document families that may be searched. Draft (the family names come from the parsed corpus file names and **must be verified by you**; see Appendix A):

```yaml
suspension_termination: [suppression-pause-suspension-termination, seller-performance-standards,
                         marketplace-terms-of-use, appeal-account-suspension-suppression, selling-privileges]
appeal:                 [appeal-account-suspension-suppression, appeal-dispute-decision,
                         suppression-pause-suspension-termination, wfs-returns-reimbursement-disputes, selling-privileges]
performance_standards:  [seller-performance-standards, suppression-pause-suspension-termination, seller-fulfilled-returns]
prohibited_products:    [prohibited-products-overview, prohibited-alcohol, prohibited-childrens-products,
                         prohibited-cosmetics, prohibited-drugs-paraphernalia, prohibited-firearms,
                         prohibited-food-products, prohibited-hazardous-items, prohibited-intellectual-property,
                         prohibited-jewelry-covered-goods, prohibited-medical-devices, prohibited-offensive-content,
                         prohibited-recalled-products]
fees:                   [referral-fees-contract-categories, wfs-fees, wfs-returns-reimbursement-disputes]
returns_disputes:       [seller-fulfilled-returns, dispute-customer-return, wfs-returns-overview,
                         wfs-returns-reimbursement-disputes, appeal-dispute-decision]
selling_requirements:   [selling-privileges, marketplace-terms-of-use, prohibited-products-overview]
other:                  []        # always a human
```

**Rules**
- The attributes from `classify` narrow the set further: `fulfilment_type=seller_fulfilled` drops the `wfs-*` families; `wfs` keeps them.
- `scope=synthetic` adds `acme-seller-agreement` where an agreement is relevant; `scope=real` never contains it.
- **The trap:** the dispute-decision appeal (once, within 30 days) is **not** the account appeal. `appeal` therefore contains both guides, and the draft must say which process applies; the classifier prompt carries an explicit example of the difference.
- **Widening (D7):** round 2 or 3 of the retrieve ladder searches all families of the scope. The trace records `route_widened`.

## 8. Node-by-node walkthrough (build order)

Estimates assume learning pace, roughly 9 to 10 working days in total.

### S0. Walking skeleton (about 0.5 day)

S0 status: skeleton built

**What:** the whole graph with **stub nodes** that only append a trace event and set fake values, plus the CLI and the trace printer. No LLM, no retrieval.
**Why first:** you see the shape of the system and learn `StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `compile`, `invoke` and `stream` before anything is hard.
**Build:** add `langgraph` (version pinned; this edits `pyproject.toml`, so we ask you first); `rag/agents/state.py` (`AgentState`, trace reducer), `rag/agents/trace.py`, `rag/agents/graph.py` (`build_graph`), one stub per node, `rag.ask --mode agentic --trace`.
**Test without LLM:** the stub graph runs in under a second; both outcomes of every conditional edge are reachable; `trace` lists nodes in order.
**Run:** `uv run python -m rag.ask "any text" --mode agentic --trace`
**Checkpoint question:** *What does a node return, and what happens to fields it does not return?*

### S1. `route` and the oracle experiment (about 1 day)

S1 status: built, E1 pending reviewed labels

**What:** the first real node and the cheapest experiment: **does routing help at all?** It needs no LLM.
**Build:** `routing.yaml`; a `doc_families` field on `SearchFilter` (Qdrant payload match for dense, filtering while walking the ranking for BM25); the `route` function (pure); a retrieval-only evaluation mode that routes with the case's **expected issue type** (the oracle) and reports doc precision@context (new metric: share of context chunks that come from an expected document) and doc recall@context against unrouted hybrid.
**Important data fact:** `expected_issue_type` in the golden set was **guessed from the source document** by a helper (`guess_issue_type`), not reviewed by a person. Before trusting E1 we review the dev labels (section 11, Q1).
**Decision gate:** if E1 shows no precision gain, **stop and rethink** before building any LLM node. Measuring before building is the point of this node.
**Test without LLM:** every family in `routing.yaml` exists in the manifest; every issue type maps to a list; `other` maps to an empty list; the filter returns only chunks of the given families.
**Run:** `uv run python -m eval.run --retrieval-only --split dev --mode agentic-oracle`
**Learn:** routing as data; filters at the retrieval layer; why an oracle gives an upper bound.
**Checkpoint question:** *If the oracle shows a 6-point precision gain, what does the real classifier have to do to keep most of it?*

### S2. `classify` and c1 (about 1.5 days)

**What:** one structured LLM call that outputs `issue_type` (enum of the 8 classes), the three disambiguating attributes, urgency and a short list of missing facts. Run **K sampled calls at temperature 0.7 (cache bypassed)** to measure agreement, plus **one temperature-0 call** that gives the final label.
**c1 (from the old plan):** `0.5*p_top + 0.5*agreement` when token log-probs are available, otherwise `c1 = agreement`. If the top-two margin is under 0.2 then `c1 = min(c1, 0.89)`. Class `other` gives `c1 = 0`. We first **check whether our Ollama version returns log-probs**; if not, c1 is the vote share and the plan says so.
**Build:** `rag/agents/prompts/classify_v1.md` (generic examples only, with the appeal-versus-dispute trap), the JSON schema, `classify` function, c1 maths in a pure function.
**Cost to measure, not guess:** K+1 short calls per case. We record per-call latency in the trace and decide K from data.
**Test without LLM:** a scripted fake provider returns fixed JSON; unit tests for agreement, margin rule, `other` equals zero, malformed JSON handled (one retry, then class `other` with reason).
**Run:** `uv run python -m rag.ask "my account was suspended, how do I appeal" --mode agentic --trace`
**Learn:** structured output with a schema; why temperature-0 repeats cannot measure uncertainty; why c1 is computed from signals and not self-reported.
**Checkpoint question:** *Why do we sample at temperature 0.7 to measure agreement but take the label from a temperature-0 run?*

### S3. GATE 1 (about 0.5 day)

**What:** a **conditional edge** function. Class `other` always goes to `handoff`. Low c1 goes to `handoff` only when `GATE1_ENFORCE=true`; otherwise it sets a flag (`gate1_shadow_fail`) and continues, so we can see what the gate *would* have done.
**Build:** `after_classify(state) -> "go" | "stop"`, config `THETA_STEP` (0.9), `GATE1_ENFORCE`.
**Test:** table-driven: (`other`, any c1), (c1 0.95), (c1 0.85 with and without enforce), missing classification.
**Learn:** conditional edges and the label-to-node map; why shadow mode comes before enforcement.
**Checkpoint question:** *Why start in shadow mode, and what number tells us when to switch enforcement on?*

### S4. `decompose` (about 0.5 to 1 day)

**What:** split the case into 1 to 4 sub-questions with a facet each (rule, deadline, process, evidence). **Skip rule:** short single-question cases (fewer than about 40 words, at most one question mark) pass through as one sub-question without an LLM call.
**Build:** prompt `decompose_v1.md`, validation (dedupe, cap at 4, fall back to the original text if the output is empty or malformed).
**Test:** fake provider; skip rule; cap; fallback.
**Learn:** a node with an internal branch (not every branch needs an edge); defensive parsing of model output.
**Checkpoint question:** *When is it better for a node to branch internally than to add a conditional edge?*

### S5. `retrieve` loop and tools (about 2 days)

**What:** the only loop. For each sub-question the node searches inside the routed families, judges evidence with the **existing signals** (dense top-1, coverage, reranker score against the floor and gate thresholds, no LLM), and either accepts it or moves down the ladder.

**The ladder (deterministic, D8)**

| Round | Action | Tool |
|---|---|---|
| 1 | Search the routed families | `search_documents` |
| 2 | Follow cross-references ("see Section X") found in round-1 chunks, then search **all families** (`route_widened`) | `get_clause`, `search_documents` |
| 3 | Re-search with a reformulated query (synonym expansion, or one short LLM rewrite) over all families | `search_documents` |

Stop as soon as every sub-question is `evidence_ok`, or at round 3, or when the token or wall-clock budget is gone.

**Tools (plain Python functions with typed arguments and a size cap on what they return)**

| Tool | Does | Built on |
|---|---|---|
| `search_documents(query, families?, doc_type?, scope?)` | Hybrid search with the floor and reranker | existing `search_with_signals` |
| `get_clause(doc_id, clause_ref)` | Returns one clause, follows a cross-reference | chunk metadata (`clause_ref`, `section_path`) |
| `open_document(doc_id, section?)` | Returns a section of a document, capped | parsed document cache |
| `find_in_document(doc_id, term)` | Lists the sections of one document that contain a term | BM25 restricted to one document |

`calculate` is Step 6.

**Before building `get_clause`:** count how many "see Section X" style cross-references the corpus really contains. If there are few, round 2 is only the widening and the cross-reference tool waits.
**Guards:** max 3 rounds, token cap per case, wall-clock cap, deduplicate evidence by chunk id, `recursion_limit` as backstop.
**Stretch S5b:** an LLM `next_action` call (choose one of reformulate, follow reference, widen, stop) in place of the fixed ladder, compared against the ladder on dev.
**Test without LLM:** fake search that returns scripted signals; the ladder advances in order; the loop stops at the cap; widened flag is set; budget exhaustion ends the loop.
**Learn:** loops with conditional edges; keeping tools boring so the model cannot misuse them; budgets.
**Checkpoint question:** *Why is round 2 widening instead of failing when the routed search is weak?*

### S6. `draft` and `handoff` (about 1 day)

**What:** `draft` merges the evidence of all sub-questions (capped at the existing context size), keeps the sibling-step expansion for how-to questions, and calls the existing generator with the configured prompt. The quote verifier and the sufficiency verdict run as today. A verdict of `no` sends the case to `handoff` with reason `OUT_OF_SCOPE`. `handoff` builds the package and ends the run.
**Handoff package (Step 5 subset):** case text, issue type + c1 + attributes, routed families (and whether widened), evidence ids with scores, reason code, trace id. Reason codes now: `OUT_OF_SCOPE`, `LOW_CLASSIFICATION`, `LOW_RETRIEVAL`, plus the guard exits `ITERATION_CAP` and `BUDGET`. Step 6 adds `UNSUPPORTED_ANSWER`, `LOW_OVERALL`, `CONFLICT`.
**Test:** fake generator; each reason code reachable; package contains the required fields and no chunk text.
**Learn:** terminal nodes; several paths to `END`; why "handoff" is a node, not an exception.
**Checkpoint question:** *What must a human reviewer be able to see in the handoff package to avoid redoing the work?*

### S7. CLI, UI and trace panel (about 1 day)

**What:** `rag.ask --mode agentic --trace` prints issue type, c1, routed families, sub-questions, ladder rounds and the answer. The Streamlit app gets an **Agentic** mode: issue-type and c1 badge, family chips, a per-node timeline with durations (using `stream` so nodes appear as they finish), evidence list (text looked up by chunk id), the answer, and a banner for handoffs with the reason code.
**Test:** component tests for the banner and timeline with canned traces. You check the UI by eye (agents cannot).
**Learn:** `stream` events versus `invoke`; presenting a trace to a human.

### S8. Evaluation integration (about 1 day)

**What:** `eval.run --mode agentic` as system C next to A and B, on **dev only**. Per-case trace summary (class, routed families, rounds used, widened or not, handoff reason). Metrics in section 11.
**Discipline:** you run the LLM evaluations. We compare B and C on dev, write down what we learned, and **freeze** the configuration before Step 7.

## 9. Trace and observability

Every node appends one event; `stream` shows them live.

```json
{"node": "classify", "t_start": 1.2, "duration_s": 9.8, "llm_calls": 4,
 "tokens_in": 2310, "tokens_out": 160,
 "decision": {"issue_type": "appeal", "c1": 0.83, "votes": {"appeal": 2, "suspension_termination": 1}},
 "flags": ["gate1_shadow_fail"]}
```

- Stored as JSONL under `data/cache/traces/` (gitignored). Ids, scores, timings and decisions only (D10).
- One trace per case; the case text is stored only in the local run, never in committed files.
- Fields mirror the metrics we report: latency per node, tokens, LLM calls, rounds, flags.

## 10. Tools: guards in one place

- Return sizes are capped (characters and number of chunks) so a tool cannot flood the prompt.
- Tools never write anything and never call the network.
- `scope` is always set; synthetic and real documents never mix.
- Unknown family or document ids return an explicit error value, not an exception, so the loop can record it and move on.

## 11. Evaluation for Step 5

**Experiments, in order**

| Id | Question | Needs | Output |
|---|---|---|---|
| E1 | Does oracle routing help? (H1) | Reviewed dev issue-type labels, S1 | doc precision@context and recall@context, routed versus unrouted |
| E2 | How good is the classifier and what does c1 look like? (H2) | S2, reviewed labels | accuracy, confusion table, c1 for correct versus wrong, c1 histogram |
| E3 | Does the full agent beat B on dev? (H3) | S0 to S7 | table below |

**E3 metrics (B versus C on dev)**

| Group | Metrics |
|---|---|
| Retrieval and citations | doc recall@context, doc precision@context, doc citation precision, section citation precision, quote verified |
| Classification and routing | classification accuracy, routing recall (expected documents inside the routed set), widening rate |
| Answerability | abstain recall, false-answer rate, handoff rate, handoff precision on expected-abstain cases |
| Cost | latency per node and total (mean, p90), LLM calls per case, tokens per case |

**Data prerequisites (owner action)**
- Q1. **Review `expected_issue_type` on the dev cases.** A small tool lists each case with its auto-guessed label and the model's proposal, and you confirm or fix. Test, holdout and holdout2 labels are reviewed later, holdout2 last and without looking at its results.
- Dev is small (45 cases); differences under about 10 points are noise. We say so in the write-up.

**Discipline:** all tuning on dev; the test split is already contaminated and stays out; **holdout2 is untouched until the single final run in Step 7**; C is run three times in Step 7 because agent decisions vary.

## 12. Risks and open decisions

| Risk | Mitigation |
|---|---|
| Wrong auto-guessed labels make E1 and E2 meaningless | Review dev labels first (Q1) |
| K+1 classification calls make every case slow | Measure per-call time; K=3; floor pre-check skips unrelated cases; shadow-mode data may show K=1 is enough |
| The local model returns malformed JSON | Schema-constrained output, one retry, then a defined fallback (class `other`, reason `MALFORMED`) |
| Misrouting hides the right document | Widening rung (D7); routing recall metric; oracle experiment shows the ceiling |
| Router needs documents that are not in the corpus (Seller Agreement removed) | The draft must say "not covered"; sufficiency verdict sends it to a human |
| LangGraph API changes between releases | Pin the version; read its docs before S0; keep nodes thin (section 3) |
| Cross-reference tool built for a corpus with few cross-references | Count them first (S5) |

**Decisions for you (my recommendation in brackets)**
1. Q1: review dev issue-type labels before S1 [yes, a 30 to 45 minute task].
2. Q2: K for c1 [3 to start; revisit after E2].
3. Q3: floor pre-check before classify, deviating from the old plan [yes].
4. Q4: deterministic ladder first, LLM `next_action` as stretch [yes].
5. Q5: GATE 1 in shadow mode first [yes].
6. Q6: class `other` always goes to a human [yes, as in the old plan].
7. Q7: add `langgraph` to `pyproject.toml` at S0 [needs your approval of the pinned version].

## 13. Definition of done for Step 5

- [ ] `rag.ask --mode agentic` runs end to end and respects the iteration, token and wall-clock caps
- [ ] Retrieval is restricted to the routed families, with widening recorded in the trace
- [ ] Class `other`, an unrelated question, or a sufficiency verdict of `no` stops the run with a reason code
- [ ] GATE 1 exists (shadow mode available) and is table-tested
- [ ] The trace shows every node, tool call, score and decision, and contains no chunk text
- [ ] The UI agentic mode shows answer, citations, issue type + c1, routed families, timeline and handoff banner
- [ ] E1, E2 and E3 results are written down (numbers, not impressions) and the configuration is frozen on dev
- [ ] All new code has LLM-free unit tests; the fast suite passes

## Appendix A. Document families in the current corpus

Derived from the parsed file names under `data/cache/parsed/`; **verify against `python -m rag.corpus manifest` before relying on it**.

| Group | `doc_family` |
|---|---|
| Account and policy | `suppression-pause-suspension-termination`, `seller-performance-standards`, `marketplace-terms-of-use` |
| Guides | `appeal-account-suspension-suppression`, `appeal-dispute-decision`, `selling-privileges`, `dispute-customer-return`, `wfs-returns-overview`, `wfs-returns-reimbursement-disputes` |
| Returns | `seller-fulfilled-returns` |
| Fees | `referral-fees-contract-categories`, `wfs-fees` |
| Prohibited products (13) | `prohibited-products-overview`, `prohibited-alcohol`, `prohibited-childrens-products`, `prohibited-cosmetics`, `prohibited-drugs-paraphernalia`, `prohibited-firearms`, `prohibited-food-products`, `prohibited-hazardous-items`, `prohibited-intellectual-property`, `prohibited-jewelry-covered-goods`, `prohibited-medical-devices`, `prohibited-offensive-content`, `prohibited-recalled-products` |
| Synthetic (scope `synthetic` only) | `acme-seller-agreement` |

## Appendix B. Glossary

- **c1:** confidence in the classification, from sample agreement (and token probability when available), not from the model's own claim.
- **Oracle routing:** routing with the human-confirmed issue type; an upper bound for what a classifier could achieve.
- **Shadow mode:** a gate that records what it would have done but does not act yet.
- **Widening:** searching all document families after a routed search came back weak.
- **Handoff:** the run stops and a human receives a package: case, evidence, reason code, trace.
- **Ladder:** the fixed sequence of retrieval attempts used by the loop.

## Appendix C. Checkpoint questions (answer before each node is built)

1. S0: What does a node return, and what happens to fields it does not return?
2. S1: If the oracle shows a 6-point precision gain, what does the real classifier have to do to keep most of it?
3. S2: Why sample at temperature 0.7 to measure agreement but take the label from a temperature-0 run?
4. S3: Why start in shadow mode, and what number tells us when to enforce?
5. S4: When is an internal branch better than a conditional edge?
6. S5: Why is round 2 widening instead of failing?
7. S6: What must a human see in a handoff package to avoid redoing the work?
