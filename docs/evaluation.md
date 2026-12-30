# Evaluation (golden set and A vs B harness)

Measures basic (A: fixed chunks, dense top-5) against hybrid (B: clause-aware chunks, BM25 + dense
+ RRF) with the same code that `rag.ask` uses (`rag.pipeline.retrieve` / `run_ask`).

## Files

| File | In git | What |
|---|---|---|
| `eval/golden.jsonl` | yes | 14 hand-reviewed seed cases: generic questions, document and section **names** only, no policy text |
| `eval/golden_local.jsonl` | no | cases drafted from the real documents and accepted by you (with `source_text`) |
| `eval/drafts.jsonl` | no | drafts waiting for review (with `source_text`) |
| `eval/results/summary_*.json` | no | one aggregate summary per run: metrics, counts, settings and `matching_levels`; no per-case data |

A case (one JSON object per line): `id`, `question`, `expected_outcome` (`answer`, `partial`,
`abstain`, `human`), `expected_issue_type`, `expected_sections` and `must_not_cite` (lists of
`{"doc": ..., "section": ...}`; `section` is optional), `notes`, `source` (`seed` or `llm_draft`),
`split`, `reviewed`. Drafted cases (`llm_draft` only; the schema refuses it elsewhere) also carry
`source_text`: the chunk the question was drafted from. It is real document text, which is why those
files are gitignored.

## Dev, test and holdout splits

Each case is `dev`, `test`, `holdout` or `holdout2`. Dev and test are fixed by the case id (the
parity of the sum of its bytes: stable, no random seed); holdout cases are labelled when they are
generated.

- **dev**: tune here (prompts, thresholds, models, the gate rule).
- **test**: **contaminated**. Its numbers were looked at while the first gate was calibrated, so
  they are informational only; never tune on it. `--split all` means dev + test.
- **holdout**: a fresh set generated AFTER the thresholds were frozen in `rag/settings.py`, from
  new seeds and new source passages, de-duplicated against every existing question. Read it once
  for the final check; if you must change the rule afterwards, generate a new holdout.
  *Relabelling note:* after the first holdout run, the owner relabelled eight `abstain` cases as
  `partial` (in-scope part answerable, specifics not covered). Its first-run numbers are
  therefore **not comparable** with later runs; later runs use the corrected labels.
- **holdout2**: generated after that relabelling and after the sufficiency prompt was written,
  from new passages, de-duplicated against every other split, the unrelated probes and every
  passage that seeded a case. Never evaluated while it was prepared; run it **once**, with the
  prompt and settings already chosen on dev. Not part of `--split all`, and the calibration tools
  refuse it. Its abstain questions come from seven clean topics (business/legal/tax advice, carriers,
  other marketplaces, in-store retail, finance, unrelated tech, general knowledge); a question that
  mixes a seller-policy topic with an unrelated detail belongs in the partial cases.

`eval.run` defaults to `--split dev` and prints a loud warning when test or holdout is included.

To recalibrate the gate (for example after adding documents):

```sh
uv run python -m eval.calibrate_gate --split all      # conservative bound: no answerable case gated
# copy GATE_DENSE_MIN / GATE_COVERAGE_MIN into rag/settings.py or .env, then freeze them
uv run python -m eval.generate_cases --n 20 --abstain 24 --partial 12 --split holdout --seed 4242
uv run python -m eval.review --accept-all
uv run python -m eval.calibrate_gate --split holdout  # evaluates the FROZEN rule; searches nothing
uv run python -m eval.run --retrieval-only --split holdout   # once; add --no-rerank to compare
```

### Holdout results (frozen rule)

2026-12-30. Gate `GATE_DENSE_MIN=0.64`, `GATE_COVERAGE_MIN=0.14`, bge reranking, hybrid,
retrieval only. Holdout: 56 cases (20 answer, 12 partial, 24 abstain; seed 4242; 1 near-duplicate
dropped while drafting; no passage reused from an older case). Gate abstain recall 21% (5/24),
false-abstain 3% (1/32). Doc recall@5 96.9%, doc MRR 0.922, section recall@5 87.5%, section MRR
0.776, overlap recall@5 87.5%. Read once; nothing was changed afterwards. The one wrongly gated
answerable case shows that the zero false-abstain result on dev + test did not carry over
perfectly; several expected-abstain labels look like partial cases (an in-scope part plus
specifics the documents lack), so some of the missed abstain cases may be label noise.

**Relabels:** three dev cases (`draft-741b873530`, `draft-170241a420`, `draft-3c9fd2d6bc`) were
relabelled by the owner from `abstain` to `partial` (in-scope part answerable, specifics not
covered), without locators. Dev is now 13 abstain / 32 answerable, test 17 / 29. The frozen gate
still gates no answerable dev or test case.

## Run

```sh
uv run python -m eval.run --retrieval-only          # retrieval metrics only, no LLM
uv run python -m eval.run                           # both modes, dev split, needs Ollama
uv run python -m eval.run --mode hybrid --verbose   # one line per case (printed, never saved)
uv run python -m eval.run --prompt-version answer_v5 --split dev   # compare with an older prompt (default is v7)
uv run python -m eval.run --split dev --no-cache    # honest latency: every answer is a live call
uv run python -m eval.run --split test              # final report only
```

Options: `--mode basic|hybrid|both`, `--split dev|test|holdout|holdout2|all`, `--limit N`, `--retrieval-only`,
`--prompt-version`, `--model`, `--expand off|procedural|always`, `--verbose`,
`--cache readwrite|writeonly|off`, `--no-cache`. A case that fails
(for example Ollama is down) is counted under "Cases with errors" and left out of the averages;
the run continues.

## The LLM cache and latency

Temperature-0 replies are cached (`LLM_CACHE_MODE`, default `readwrite`), so an unchanged repeat
run is served from disk in milliseconds. Every run prints, right under the table, `LLM cache: X of
N answers served from cache.` and, when X > 0, a note that quality metrics are still valid while
latency is only meaningful for live calls.

- **Why quality is still valid:** at temperature 0 the same prompt, model and options give the same
  reply, so a replay scores exactly like a live call (the cache key includes the model, both
  prompts, the schema and the options, so any change is a miss). Token means keep the original
  counts.
- **Latency** (mean, median, p90) is computed only over live (uncached) calls; the table also shows
  `Live (uncached) calls` and `Answers served from cache`. When every answer was cached it shows
  `n/a (all cached)`. Retrieval-only latency is retrieval time (nothing to cache).
- **`--no-cache`** (same as `--cache writeonly`) never reads the cache but still stores the fresh
  replies for later runs. `--cache off` neither reads nor writes. The default stays `readwrite`.
  The mode is recorded as `cache_mode` in the summary settings. Use `--no-cache` for any run whose
  latency you want to compare, for example v5 vs v6:

```sh
uv run python -m eval.run --split dev --no-cache --prompt-version answer_v5
uv run python -m eval.run --split dev --no-cache --prompt-version answer_v6
```

## Three matching levels

How retrieval is compared with the expected sources (`expected_sections`):

1. **Document level.** The expected document is part of the chunk's doc id or title; section names
   are ignored and each document counts once. This works for both chunkings, so it is the fair
   A vs B comparison. Rows: doc recall@5, doc MRR, doc recall@context.
2. **Section level.** The document and the section name both match. Fixed chunks have no section
   path, so this level is **n/a for A basic** in the table (a 0 would only measure the chunker, not
   the retrieval). Read these rows for B only.
3. **Text overlap.** For drafted cases the source chunk is known: a top-5 hit counts when it shares
   at least half of the source's distinct words (lowercase word sets). This is independent of
   section names, so it also compares A and B fairly. It is blunt: a fixed window that covers
   most of the source passes; two half-windows may not. Cases without `source_text` (seeds, old
   rows, out-of-scope questions) are left out.

## Metrics

Computed per case, then averaged over the cases that have the data; the table shows `(n=...)`, the
number of cases behind each rate, and a dash means "not available". A `WARNING small sample` line
lists every metric computed from fewer than 10 cases. With about 30 cases a few points are noise.

- **Recall@5 / MRR (top 5)**: ranked hits only; steps added by sibling expansion are left out.
  **Recall@context** also counts them. Cases without expected sections (out-of-scope) are skipped.
- **Citation precision / recall** (document and section level): cited chunks vs expected sources.
  Document-level precision does not punish a valid supporting chunk from the right document.
  Precision is undefined (dash) when nothing was cited.
- **Quote verified rate**: share of claims whose quote was found in a cited chunk (after the
  citation auto-repair).
- **Trap rate** (lower is better): per case with `must_not_cite`, was such a chunk cited? Shown with
  the number of trap cases. For A the traps are checked by document.
- **Answerability** (binary: the system "answers" when it gives at least one claim):
  abstain recall, abstain precision (of the cases with no claim, how many should have been
  refused), answerable recall, answerable precision (of the cases with claims, how many were
  answerable, i.e. expected `answer` or `partial`), false-answer rate (expected abstain or human
  but claims given) and partial-flag rate (answers that list `not_covered` or `missing_info`).
  `human` counts as abstain. Each comes with its count.
- **Outcome accuracy, 3-class** (secondary): answer / partial / abstain, with `partial` predicted
  whenever `not_covered` is non-empty. The model nearly always lists a gap, so this score mostly
  measures that habit; use the answerability rows.
- **Relevance floor** (basic and hybrid; see `docs/ask.md`): share of cases blocked, block rate
  of expected abstain/human cases, and the **false-block rate** of answer/partial cases (must be
  0). Blocked cases retrieve nothing and give no claims, so they count as abstentions (and as
  retrieval misses if they were answerable), skip the gate (the gate rows then count the other
  cases only) and are left out of latency/token/cache rows. `--no-floor` turns the floor off;
  `--probes` also retrieves the 40 unrelated probes of `eval/probes_unrelated.jsonl` and reports
  the share blocked (no LLM; nothing is tuned on it). Thresholds come from
  `python -m eval.calibrate_floor` (dev + test answerable cases and the probes; holdout never).
- **Sufficiency** (prompts `answer_v7` and later, see `docs/ask.md`): how often the model's own
  verdict is `no` on expected abstain/human cases (recall) and on answer/partial cases (false-no
  rate, must be low), the share of `partly` verdicts, and the total of claims dropped after a
  `no`. Cases without a verdict (older prompts, floor or gate blocks) are left out. A `no` gives
  no claims, so it also counts as an abstention in the answerability rows. `--no-sufficiency`
  keeps the claims of a `no` (the verdict is still recorded).
  *Why `answer_v7` is the default (dev, hybrid, 45 cases, no cache; v6 / v7 / v7 `--no-sufficiency`):*
  abstain recall 53.8% / 76.9% / 69.2%, false-answer rate 46.2% / 23.1% / 30.8%, verdict `no` on
  answerable 0.0% (n=32), answerable recall 100% in all three, quote verified 97.5 / 98.9 / 98.9%,
  prompt tokens +28%, latency mean 15.4 / 16.4 / 14.6 s. Small sample (13 expected-abstain cases):
  confirm once on holdout2 in the final run.
- **Confidence gate** (hybrid only; see `docs/ask.md`): gated share of cases, gate abstain recall
  (expected abstain/human that the gate stopped) and gate false-abstain rate (answer/partial cases
  it stopped). Gated cases give no claims, so they count as abstentions in the answerability rows
  and are left out of latency/token/cache rows. They are computed without an LLM, so
  `--retrieval-only` reports them; `--no-gate` switches the gate off. The gate is deliberately
  conservative: `python -m eval.calibrate_gate --split all` proposes thresholds just below the
  lowest answerable value in dev + test (no answerable case gated; nothing is optimised against
  abstain cases, and test is contaminated, so this is an informational bound, never holdout).
  Expect low abstain recall; the real fix for out-of-scope questions is a sufficiency check
  (future work). Recalibrate after adding documents.
- **Operational**: latency is wall time per case over live calls only (see above; with
  `--retrieval-only` it is retrieval time), tokens, cache hit rate.
- **B vs A** column: percentage-point difference for rates, relative change for cost metrics.

## Growing the golden set

```sh
uv run python -m eval.generate_cases --n 30   # drafts questions with the local LLM into eval/drafts.jsonl
uv run python -m eval.review                  # interactive: [a]ccept [e]dit [o]utcome [s]kip [q]uit
uv run python -m eval.review --accept-all     # no questions: accept every draft with a valid outcome (alias --yes)
uv run python -m eval.backfill_source_text    # one time: add source_text to older drafted rows
uv run python -m eval.generate_cases --partial 10   # more partial cases (a key seller fact missing)
uv run python -m eval.generate_cases --abstain 20   # more out-of-scope cases (near-duplicates are dropped)
```

Chunks are sampled across all documents; the LLM drafts one question per chunk, some partial
variants and a few out-of-scope questions. Accepted cases go to `eval/golden_local.jsonl` and are
picked up by `eval.run` automatically. Only `eval.review` without `--accept-all` ever waits for
input. `eval.backfill_source_text` needs no LLM: it finds each drafted row's source chunk (by its
saved chunk id, or by locator, picking the chunk that shares the most words with the question) and
skips ambiguous ones, printing counts. Everything derived from the real documents stays local
(gitignored).
