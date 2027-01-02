# Agent: the S0 walking skeleton

Step 5 builds the agent as a LangGraph graph (design: `plan.md`). **S0 is the whole graph with stub
nodes**: no LLM, no retrieval, no Ollama. Every value you see is fake. The point is to learn the
LangGraph pieces on a graph small enough to read in one sitting. Steps S1 to S6 replace the stubs one
by one; the graph, the gates and the trace stay.

```sh
uv run python -m rag.ask "any text" --mode agentic            # happy path, prints trace + decision
uv run python -m rag.ask "any text [gap]" --mode agentic --trace   # also writes the JSONL trace
uv run python -m rag.ask "any text [lowc1]" --mode agentic    # shadow GATE 1 flag on `classify`
GATE1_ENFORCE=true uv run python -m rag.ask "any text [lowc1]" --mode agentic   # now it stops
```

`--mode agentic` is not a retrieval mode: it is deliberately absent from `rag.constants.MODES`
(which `eval` and the demo iterate). `--trace` works only with `--mode agentic`.

## The files (`rag/agents/`)

| File | What it is |
|---|---|
| `constants.py` | Node names, issue types, reason codes, the mode name `agentic` |
| `state.py` | `AgentState`, the dictionary every node reads and updates (with the reducers) |
| `trace.py` | `TraceEvent`, the `traced` decorator, `format_trace`, `write_trace` |
| `nodes/stubs.py` | One fake node per box of the graph, except `route` (real since S1); they obey markers in the case text |
| `gates.py` | The conditional edges as pure functions, plus `stop_reason` and the GATE 1 shadow wrapper |
| `graph.py` | `build_graph`: add nodes, add edges, compile |
| `runner.py` | `run_agent` (invoke) and `stream_agent` (stream) |
| `cli.py` | What `rag.ask --mode agentic` prints |

## Concept map (line numbers are for S0; use the function names if they drift)

| Concept | Meaning | Where |
|---|---|---|
| State | A `TypedDict` all nodes share | `state.py:29` `AgentState` |
| Node | Function: state in, **partial update** out. Fields it does not return keep their value | `nodes/stubs.py` (`precheck`, ...); registered at `graph.py:79` |
| Reducer | How an update merges into a field. `Annotated[list, operator.add]` appends, no reducer replaces | `state.py:40,47,48` (`evidence`, `flags`, `trace`) |
| Edge | "After A always run B" | `graph.py:81,89,90,95,96` |
| Conditional edge | A function returns the next node's name | `graph.py:83-94`, functions in `gates.py:98-116` |
| Loop | A conditional edge whose target is its own source | `graph.py:91-93` (`RETRIEVE` lists itself) |
| `START` / `END` | Entry and exit; every path, handoffs included, ends at `END` | `graph.py:81,95,96` |
| `compile()` | Validates the wiring and freezes the graph | `graph.py:98` |
| `invoke` | Run to the end, get the final state | `runner.py:43` |
| `stream` | Yield `{node: update}` after every node (`stream_mode="updates"`) | `runner.py:61` |
| `recursion_limit` | Hard cap on graph steps, a safety net behind our round cap | `graph.py:51` (`recursion_limit`), set with `with_config` at `graph.py:98` |

Things the installed version (langgraph 1.3.6) does that are worth knowing:

* **Edge functions cannot write state.** So the reason a run stops is computed by one pure function,
  `gates.stop_reason`, used by the edges (to pick `handoff`) and by the `handoff` node (to fill in the
  reason code). The GATE 1 shadow flag has the same problem; `gates.record_gate1_shadow` wraps the
  `classify` node and appends `gate1_shadow_fail` to that node's own update (no extra node, no copy of
  the rule in every `classify`).
* **A node that returns a key missing from `AgentState` loses it silently.** No error. Test the final state.
* **The default `recursion_limit` is 10007.** We lower it to `AGENT_MAX_ROUNDS + 10`.
* `stream(..., stream_mode="updates")` yields `{node_name: update}`; the update is exactly what the
  node returned (after `traced` added its trace event). Reducer fields that no node touched start as `[]`.
* Nodes are wrapped by `traced` inside `build_graph`, so you pass plain functions in `nodes=`.
  A node describes itself with `trace.note(update, decision, llm_calls=..., tokens_in=...)`; ids,
  scores and decisions only, never chunk text or case text.

## Markers (stubs only)

The stubs look only for these strings in the case text; no marker means the happy path.

| Marker | Effect | Ends in |
|---|---|---|
| (none) | c1 0.95, evidence ok in round 1 | `deliver` |
| `[unrelated]` | `precheck` blocks | handoff `OUT_OF_SCOPE` |
| `[other]` | class `other` | handoff `OUT_OF_SCOPE` |
| `[lowc1]` | c1 0.70. `GATE1_ENFORCE=false`: flag `gate1_shadow_fail`, carry on. `true`: stop | `deliver`, or handoff `LOW_CLASSIFICATION` |
| `[gap]` | sub-question `q2` never gets evidence; round 2 widens the route (`route_widened`) | handoff `LOW_RETRIEVAL` after `AGENT_MAX_ROUNDS` rounds |
| `[nosuff]` | draft says `sufficiency: no` | handoff `OUT_OF_SCOPE` |

## What the trace looks like

```
$ uv run python -m rag.ask "any text" --mode agentic
node       secs  decision                                        flags
precheck   0.00  blocked=False, dense_top1=0.82
classify   0.00  issue_type=appeal, c1=0.95, votes={"appeal":3}
route      0.00  families=[...], reason=appeal: N families
decompose  0.00  sub_questions=["q1","q2"]
retrieve   0.00  round=1, ok={"q1":true,"q2":true}
draft      0.00  sufficiency=yes
deliver    0.00  decision=deliver
7 nodes | 0.00s | 0 LLM calls | tokens 0 in / 0 out

Decision: deliver
```

With `[gap]` the `retrieve` row appears three times (the third `ok` still has `q2: false`), the second
carries the flag `route_widened`, and the run ends with `handoff ... reason_code=LOW_RETRIEVAL`.

`--trace` also writes one JSON object per event to `data/cache/traces/<time>-<id>.jsonl` (gitignored).

## Settings (environment variables or `.env`)

| Setting | Default | Meaning |
|---|---|---|
| `THETA_STEP` | 0.9 | GATE 1: c1 strictly below this is a gate miss |
| `GATE1_ENFORCE` | false | false = shadow mode (record the flag, keep going); true = stop with `LOW_CLASSIFICATION`. Class `other` always stops |
| `AGENT_MAX_ROUNDS` | 3 | Retrieve rounds before `LOW_RETRIEVAL` |
| `AGENT_TOKEN_CAP` | 6000 | LLM tokens (in + out) per run before `BUDGET` |
| `AGENT_WALL_CLOCK_S` | 90.0 | Seconds per run before `BUDGET` |
| `TRACE_DIR` | `data/cache/traces` | Where `--trace` writes |

Budget is checked where it matters in S0: after each retrieve round with a gap left (a complete
evidence set is never thrown away). The token numbers stay 0 until real nodes report usage.

## Tests

`uv run pytest tests/agents` (no database, no LLM). Gates are tested as tables on plain dicts
(`test_gates.py`), the graph end to end per marker (`test_graph.py`), the trace on its own with a fake
clock (`test_trace.py`) and the CLI through `main()` (`test_cli.py`).

**Checkpoint question (S0):** what does a node return, and what happens to fields it does not return?

# S1: route and the oracle experiment

S1 makes `route` real and measures, with no LLM, whether routing can help at all. Status: built;
**E1 waits for reviewed dev labels.**

## The files

| File | What it does |
|---|---|
| `rag/agents/routing.yaml` | Routing as data: issue type -> document families; plus the synthetic agreement family and the issue types it is added for |
| `rag/agents/routing.py` | `load_routing()` (validates the file), the pure `route(issue_type, scope, attributes, widened)` and `RouteDecision` |
| `rag/agents/nodes/route.py` | The real `route` node: reads `classification` and `scope`, writes `route = {families, widened}`. `build_graph` uses it by default |
| `rag/retrieval/families.py` | Family -> document ids, read from the corpus manifest (chunks do not store a family) |
| `rag/retrieval/search.py` | `SearchFilter(doc_families=...)`: dense (Qdrant `doc_id` allow-list), BM25 (filter while walking the ranking), hybrid (both legs, fusion unchanged) |
| `rag/agents/constants.py` | `ISSUE_TYPE_DESCRIPTIONS`: one line per class, shown in the review tool and later quoted by the S2 prompt |
| `eval/review_labels.py`, `eval/label_proposal.py` | The label-review tool and its optional model second opinion |
| `eval/metrics.py` | New: `doc_precision_at_context`, `doc_recall_at_context`, `routing_recall`, `paired_comparison` |
| `eval/oracle.py` | The `agentic-oracle` evaluation mode (called from `eval.run`) |

The routing rules (`route`, in this order): unknown or `other` gives no families (nothing to restrict);
`widened` gives every family of the scope; otherwise the issue type's families, minus `wfs-*` when
`fulfilment_type` is `seller_fulfilled`; in the `synthetic` scope the agreement family is added for the
issue types listed in the yaml (an assumption, see the docstring).
There are 8 classes; `selling_requirements` (account setup and approval, selling privileges, terms of
use) was added before S2 because such questions had no class and `other` always goes to a human. Empty families mean "do not
restrict the search", never "find nothing". Changing `routing.yaml` needs no code change; the tests
check that every family exists in the manifest (`data/cache/manifest.json`, made by
`uv run python -m rag.corpus manifest`) and that every real family is reachable.

## Step 1 for you: review the dev labels (about 15 to 30 minutes for 45 cases)

The labels were guessed from document names. Confirm or fix each one:

```sh
uv run python -m eval.review_labels --split dev              # Enter = accept, 1-8 = set, s skip, b back, ? help, q quit
uv run python -m eval.review_labels --stats                  # progress per split (holdout2 is never shown)
uv run python -m eval.review_labels --split dev --propose    # also shows a model's second opinion (local Ollama)
uv run python -m eval.review_labels --split dev --redo       # revisit reviewed cases
```

Each decision is saved at once (atomic rewrite of the case's own golden file), so you can quit any
time and continue later. Only reviewed cases get `"issue_type_reviewed": true`. `holdout2` is refused.

### Less typing: `--auto`

```sh
uv run python -m eval.review_labels --split dev --auto --dry-run   # table and disagreements, writes nothing
uv run python -m eval.review_labels --split dev --auto             # writes the safe labels
uv run python -m eval.review_labels --split dev                    # then review only what is left
```

Rule A (no LLM): an expected outcome of `abstain` or `human` is class `other` (`issue_type_source:
auto-rule`). Rule B: for answerable cases the local model proposes a class (one temperature-0 call per
case, cached); if it agrees with the document-name guess the label is accepted (`auto-agreed`),
otherwise the case stays unreviewed and is listed. Cases a person reviewed are never touched. The plain
loop afterwards shows only the unreviewed cases, with the cached proposal next to the guess. Each label
records who vouches for it: `human`, `auto-rule` or `auto-agreed` (`--stats` counts them).

**Caution (circularity):** when the S2 classifier and the proposal model are the same model, accuracy
measured on `auto-agreed` labels is circular (the model is graded on answers it helped write). Report
accuracy on human-reviewed labels separately from accuracy on auto-agreed ones. The oracle run prints
`labels: H human, A auto-agreed, R auto-rule, U unreviewed` and saves the counts in its summary JSON.

### Keeping holdout2 out of reach (`skip_splits` and the line-level rewrite)

`load_cases(..., skip_splits=READ_ONLY_SKIP)` drops the lines of holdout2 on the RAW text (a regex on
`"split": "holdout2"`) before `json.loads`, so a read-only tool never parses, validates or logs those rows.
`oracle`, `eval.run` (except `--split holdout2`), the two calibrators, `time_rerank` and `review_labels` use it.
Tools that need every row (`review.py`, `generate_cases.py`, `backfill_source_text.py`) keep the default.
Caveat: a skipping load cannot see skipped ids, so the cross-split duplicate-id check needs a full load.
`review_labels` saves with `replace_cases`: only the line of the decided case is re-written (matched by id);
every other byte (holdout2, other splits, blank lines, odd formatting) is copied unchanged, via `<file>.tmp` and `os.replace`.
A guard test fails when a new `eval/` tool calls the loader without `skip_splits` and is not on its allow-list.

## Step 2: the oracle run (E1)

```sh
uv run python -m eval.run --retrieval-only --split dev --mode agentic-oracle
```

For each answerable dev case with an expected document it runs hybrid retrieval unrouted and routed
with the case's EXPECTED issue type (an oracle: a perfect classifier), same top_k and settings, relevance
floor off in both arms. Cases labelled `other` cannot be routed and are searched unrouted (counted).
While any label is unreviewed it prints a `PREVIEW` banner and saves `labels_reviewed: false` in the summary
JSON: such a run must not be used for the decision gate. Dev has 45 cases, so differences under about
10 points are noise: read the paired better/worse/unchanged counts. Only `--retrieval-only`, only dev
or test; the mode is deliberately not in `rag.constants.MODES`.

**Decision gate (plan.md, S1):** if E1 shows no precision gain, stop and rethink before building any
LLM node. Measuring before building is the point of this node. (H1: precision up by at least 5 points
and no case loses document recall.)

## Tests

`uv run pytest tests/agents tests/eval tests/retrieval/test_family_filter.py`: the routing rules as a
table, the yaml checks (the manifest test prints an `UNVERIFIED` list and is skipped when the manifest
file is missing), the filter on a tiny real index, the review tool with scripted keystrokes on temp
copies of golden files, and the oracle metrics with a fake retrieval.

**Checkpoint question (S1):** if the oracle shows a 6-point precision gain, what does the real
classifier have to do to keep most of it?
