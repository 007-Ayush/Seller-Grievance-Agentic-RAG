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
model is given), `--json` (one JSON object instead of text), `--stream` (see below), `--no-floor`
(see *Relevance floor*). Every run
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

**Sibling expansion** (`--expand procedural|always|off`; `--no-expand` is an alias for `off`). By
default (`EXPAND_MODE=procedural`) it runs **only for how-to questions**: wording such as "how do
I", "steps", "process", "reverify" (see `is_procedural` in `rag/retrieval/query.py`). For other
questions ("how long do I have to appeal?") it is skipped, which keeps the context short and the
answer fast; the CLI and the demo then show `expansion: skipped (not a how-to question)`.
`always` expands for any retrieved numbered step (the earlier behaviour); `off` (or
`EXPAND_SIBLINGS=false`) never expands. A flag or the demo's *Step expansion* selector wins over the
settings. When one of the best 8 hits (`EXPAND_TOP_N`) is a numbered step (its section path ends in
`Step <n> ...`), that step anchors a **procedure block**: the section's intro chunk, then every
numbered step of the section in step-number order (several chunks of one step keep document
order). Steps that were not retrieved are added; steps that were retrieved on their own move into
the block, so nothing appears twice. At most 4 chunks and about 700 tokens are added in total;
boilerplate is skipped. The block sits where its best-ranked member was. For how-to questions the
best block goes to the very front, so its chunks get labels `C1..Cn` (`procedure_first` and
`expansion` in `--json`).
Added chunks are labelled *expanded step*, have no score, and make the context longer than `-k`.
The blocks come from the chunks already stored in `bm25.json`, so nothing needs re-ingesting.
Settings: `EXPAND_MODE=procedural`, `EXPAND_SIBLINGS=true`, `EXPAND_TOP_N=8`, `EXPAND_MAX=4`,
`EXPAND_MAX_TOKENS=700`. (`EXPAND_MAX` stays 4: intro plus three steps need 4 when no step was
retrieved, and steps with several chunks need more.)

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
uv run python -m rag.search ".." --mode hybrid --expand off --no-synonyms   # the plain ranking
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
`! quote not found in cited source`. **Citation auto-repair** (deterministic, no LLM): when the
quote is not in the cited chunk(s) but is found, with the same check (substring for text chunks,
the table-row rule below for table rows), in one or more OTHER retrieved chunks, the citation is
moved to those chunks; the claim counts as verified and is not flagged. The CLI prints a neutral
line `(citation corrected: quote found in [2] instead of [1])` and the demo a grey note; `--json`
has `citation_corrected`, `corrected_from` and `citations_corrected`. A claim with no valid label
at all is never repaired (it stays `no valid citation`), and an empty quote cannot be repaired.
Quotes from table-row chunks (rendered as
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
`answer_v7`) picks the file; for one run use `--prompt-version answer_v6` (CLI) or the
`PROMPT_VERSION` environment variable. `answer_v7` (the default, `SUFFICIENCY_ABSTAIN=true`) is
`answer_v6` plus a sufficiency verdict, described below; `answer_v6` stays selectable and is the
baseline it was compared with. `answer_v6` is the same behaviour as
`answer_v5` in about 45% of the words (about 560 vs 1250): 11 short numbered rules and one compact
example. On the dev split it was at least as good as v5 on every measured metric with about a third
fewer prompt tokens, so it became the default (until v7); v1 to v6 stay selectable. `answer_v5` is
`answer_v4` plus a rule on step numbers: use
the number exactly as in the source heading, never renumber or invent one; a second chunk of the
same step is written `Step 2 (additional detail): ...`; claims from an intro or an FAQ are not
numbered steps; there are no more `Step N` claims than distinct steps in the sources. Besides the
prompt, a deterministic check compares the `N` of a claim that starts `Step N` with the heading
number of the chunk it cites; on a difference the claim gets the warning `step number does not
match the source heading` (CLI `!` line, amber flag in the demo). It is a separate warning: it does
not count against *claims verified*. `answer_v4` is `answer_v3` plus three rules: when the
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

### Self-assessed sufficiency (`answer_v7`, the default)

`answer_v7` is `answer_v6` plus a first step in the same LLM call: before any claim the model
writes `sufficiency: {verdict: yes | partly | no, reason}` (do the sources answer the question?).
No second call, so no extra latency beyond a few tokens. It is the default; to go back use
`--prompt-version answer_v6` (`PROMPT_VERSION` for the demo). The dev comparison that justified
the switch is in `docs/evaluation.md`.

- `yes` / `partly`: the answer is shown as before, with the verdict as one line above it.
- `no`, with `SUFFICIENCY_ABSTAIN=true` (default): an abstention. Any claims and questions to the
  seller the model wrote anyway are dropped (`suppressed_claims` counts them); the CLI and demo
  show the reason, the one-line gap and the closest documents (titles only). This is a third,
  separate kind of refusal: the relevance floor and the gate fire before the model is called and
  say so; this one comes from the model after it read the sources (`abstained_by_model` in
  `--json`).
- `--no-sufficiency` (`SUFFICIENCY_ABSTAIN=false`) only stops the verdict from being applied: it is
  still asked for and shown, and the claims are kept.
- Prompts v1 to v6 do not ask for it; replies without the field parse as before.

The model's judgement is not checked against anything: the dev comparison (`eval.run` rows
"Sufficiency") shows how often a `no` is right.

## Relevance floor (basic and hybrid, tier 1)

A question clearly unrelated to every policy document (a recipe, football, Python) retrieves
**nothing**: no chunks, no sources, no model call. The test is the best raw dense cosine
similarity of the question: below the floor of the mode, the search stops right after the dense
step (`rag/floor.py`, `BelowFloor`). The CLI prints `No relevant sources (unrelated question):
unrelated: dense 0.45 < 0.62`, the demo shows a warning with the same words and no source list,
and `--json` has `floor_blocked` and `floor_reason`. Do not confuse it with the gate below:

| | Relevance floor | Confidence gate |
|---|---|---|
| Message | `No relevant sources (unrelated question)` | `Abstained: weak evidence` |
| Modes | basic and hybrid | hybrid only |
| Shows | no sources at all | the closest documents, marked low confidence |
| Order | first | second (only runs when the floor passed) |

Settings: `RETRIEVAL_FLOOR_ENABLED=true`, `RETRIEVAL_FLOOR_DENSE_HYBRID=0.62`,
`RETRIEVAL_FLOOR_DENSE_BASIC=0.52` (the two chunkings have different similarity scales). The
hybrid floor stays below `GATE_DENSE_MIN` (0.64). `--no-floor` (also on `rag.search` and
`eval.run`) and the demo's *Block unrelated questions* checkbox turn it off.

**Calibration.** `uv run python -m eval.calibrate_floor` measures the best dense similarity of
every answerable dev + test case and of the committed probes `eval/probes_unrelated.jsonl` (40
generic unrelated questions, 8 adjacent ones such as other marketplaces or Walmart as a shopper).
The floor is `lowest answerable - 0.03`, or, when the unrelated probes are separable from the
answerable cases, just above the highest unrelated probe (`+ 0.02`), whichever is lower, rounded
down to 2 decimals. So it never blocks a known-answerable case (0 of 61 on dev + test, both
modes). On the probes, hybrid at 0.62 blocks 40 of 40, basic at 0.52 blocks 29 of 40 (the fixed
chunks' similarities of unrelated and answerable questions overlap, so basic cannot do better
without blocking real questions). Adjacent probes (other marketplaces, taxes) are **not** caught by
the floor: they sit near policy topics; the gate catches some, and the rest needs a sufficiency
check (future work). The holdout split is never used.

## Confidence gate (hybrid only)

When the retrieved evidence is clearly weak, hybrid (B) abstains **without calling the LLM**: it
explains what happened, shows the signal values against the thresholds and the closest documents
(marked low confidence), and suggests rephrasing or contacting Seller Support. Basic (A) is never
gated, so it stays the baseline. The rule is tiny: abstain when the best dense cosine similarity is
below `GATE_DENSE_MIN` (0.64) **or** the idf-weighted share of the question's topic words found in
the top hits is below `GATE_COVERAGE_MIN` (0.14). The reranker scores are recorded but not used.

**The gate is deliberately conservative.** Each threshold sits just below the lowest value any
answerable golden case (answer + partial, dev + test) has, so on those 58 cases it never wrongly
silences a question (false-abstain 0%). The price is recall: it catches about 38% of the
expected-abstain cases on dev, 12% on test, 24% overall (8 of 33), the clearly unrelated ones
(accounting, payroll, scams, market research). Out-of-scope questions that mention Walmart and sit
near a policy topic (taxes, other marketplaces, physical stores) still pass; stricter thresholds
would start silencing real questions. It demonstrates the mechanism; revisit the thresholds when
more documents are added. The real fix for out-of-scope questions is a **sufficiency check**
(an LLM asking "do these sources directly answer the question?"), which is future work.

```sh
uv run python -m rag.ask ".." --no-gate        # ask anyway (also on rag.search, eval.run)
uv run python -m eval.calibrate_gate --split all   # propose thresholds (dev + test), recall per split
```

**Recalibrating when documents are added:** re-ingest, run the command above and copy the proposed
`GATE_DENSE_MIN` / `GATE_COVERAGE_MIN` into `rag/settings.py` or `.env`. The proposal is only the
bound below the lowest answerable value (no search, nothing optimised against abstain cases); the
test split is contaminated, so `--split all` is an informational bound, and the holdout split is
never used for it. The demo's example list has one labelled out-of-scope question that the gate
catches.

The signals (`rag/retrieval/signals.py`) are cheap and imperfect. Calibration prints the AUC of
each signal and the abstain recall / false-abstain trade-off. `GATE_ENABLED=false` turns the gate
off everywhere; the demo has a checkbox.

## Cross-encoder reranker (hybrid only)

A bi-encoder embeds the question and each passage separately; a cross-encoder reads both together
and scores the pair, which tells "answers this" from "merely on a related topic" much better.
Hybrid takes the top `RERANK_CANDIDATES` (20) fused candidates, scores them with a local
cross-encoder (fastembed/ONNX; no extra dependency), orders them by that score (ties keep the RRF
order), then applies the duplicate collapse and the top-k cut, then the procedure expansion.
Each hit shows `rerank` next to its fused `score`. Basic (A) is untouched. Nothing is cached.

```sh
uv run python -m rag.ask ".." --no-rerank     # keep the RRF order (also on rag.search, eval.run)
RERANK_MODEL=Xenova/ms-marco-MiniLM-L-6-v2 uv run python -m rag.search ".."   # smaller, faster model
```

The default is `BAAI/bge-reranker-base` (best on dev: doc MRR 0.983, section recall@context
98.3%, about +0.5 s of retrieval per query).

- The model downloads once into `data/cache/models` (bge-reranker-base is about 1 GB, MiniLM-L-6
  about 1 GB) and works offline afterwards. Names: `TextCrossEncoder.list_supported_models()`.
- **Fallback:** if the model cannot be loaded (offline first run, missing), one warning
  `rerank unavailable: using RRF order` is printed (CLI/UI) and the search continues in RRF order;
  the gate then uses its dense + coverage rule.
- **Gate:** the reranker adds the signals `rerank_top1` / `rerank_top3_mean` (raw logits, not 0..1).
  They are recorded and shown in the calibration table for information only: with an AUC of about
  0.77 they are no better than dense similarity or coverage, so the gate rule does not use them.
- **Latency:** scoring 20 short passages should cost well under 1.5 s per query; measure it with
  `uv run python -m eval.time_rerank [--model NAME]` (retrieval with and without the reranker).
- Settings: `RERANK_ENABLED=true`, `RERANK_MODEL`, `RERANK_CANDIDATES=20`, `RERANK_BATCH=16`.
  The demo has a "Rerank with cross-encoder" checkbox.

## What is cached (all gitignored)

| Path | Content |
|---|---|
| `data/cache/chunks_fixed/` | fixed-size chunks, one JSONL per document |
| `data/cache/llm/llm.sqlite3` | model replies for temperature-0 calls, keyed by sha256(model, prompts, schema, options); repeated questions answer instantly |

## Settings (environment variables or `.env`)

`LLM_PROVIDER=ollama`, `LLM_MODEL_MAIN=qwen3:30b-a3b-instruct-2507-q4_K_M` (answers),
`LLM_MODEL_FAST=qwen2.5:7b` (cheap steps; unused until the agent steps),
`OLLAMA_HOST=http://127.0.0.1:11434`,
`LLM_NUM_CTX=8192`, `LLM_MAX_TOKENS=1400`, `LLM_TIMEOUT_S=180`, `LLM_CACHE_DIR=data/cache/llm`, `LLM_CACHE_MODE=readwrite` (or `writeonly`: always live, still
stores; `off`: no cache),
`PROMPT_VERSION=answer_v7`, `GATE_ENABLED=true`, `GATE_DENSE_MIN=0.64`, `GATE_COVERAGE_MIN=0.14`,
`RETRIEVAL_FLOOR_ENABLED=true`, `RETRIEVAL_FLOOR_DENSE_HYBRID=0.62`,
`RETRIEVAL_FLOOR_DENSE_BASIC=0.52`, `SUFFICIENCY_ABSTAIN=true` (only matters for `answer_v7`).
The agent settings (`THETA_STEP`, `GATE1_ENFORCE`, `AGENT_MAX_ROUNDS`, `AGENT_TOKEN_CAP`,
`AGENT_WALL_CLOCK_S`, `TRACE_DIR`) are in `docs/agent.md`.
To use another model, run `ollama pull <name>`, then either `LLM_MODEL_MAIN=<name> uv run
python -m rag.ask ...`, set it in `.env`, or pass `--model <name>`. Settings are read from the
environment and `.env` (names are the field names in upper case, no prefix), and the model used is
shown in the output footer. Calls to Ollama never
use a proxy. If a reply looks cut off, raise `LLM_MAX_TOKENS`.
