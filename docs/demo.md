# Demo UI

```sh
uv sync
ollama serve &                        # if it is not already running
uv run streamlit run demo/app.py      # http://127.0.0.1:8501
```

The page calls the same `rag.pipeline.run_ask` as `python -m rag.ask`, so answers, citations and
quote checks are identical to the command line (see [`ask.md`](ask.md)). Runs fully locally:
excerpts come from the local corpus, so do not share screenshots of real-corpus answers publicly.

## Panels

| Where | What it shows |
|---|---|
| Sidebar: Mode | Basic RAG (Version A) or Hybrid RAG (Version B). Agentic (Version C) is a disabled button until Step 5. |
| Sidebar: Scope | `real` or `synthetic`. Never mixed in one search. |
| Sidebar: Chunks (k) | 3-12; default 5 for basic, 8 for hybrid. One slider per mode in compare mode. |
| Sidebar: Compare | Runs basic and hybrid on the same question, side by side. |
| Sidebar: Example questions | The 14 questions in `eval/seed_questions.md` (3 generic ones if the file is missing). |
| Sidebar: Expand step sequences | On by default. Hybrid only: when a numbered step is found, its neighbouring steps are added (see below). |
| Sidebar: Expand policy synonyms | On by default. Hybrid only: the policy's own terms for the seller's wording are added to the search (see below). |
| Sidebar: Model, prompt version | Read-only. Change them with `LLM_MODEL_MAIN` / `PROMPT_VERSION` (see `ask.md`). |
| Status line | Mode, model, latency, tokens, `claims verified X/Y`, cache hit or miss. |
| Answer | One card per claim: the claim, citation badges `[1]`, the sources as title > section (updated date), the verbatim quote, and an orange flag when the quote was not found or no citation is valid. |
| Not covered / Missing information | Parts of the question the sources cannot answer, and facts the seller did not give. |
| Interpreted as | Above the answer (and above the sources while it streams): how the seller's wording was read, e.g. "reverify" as appeal / reinstatement. Only when a synonym rule applied. |
| Retrieved chunks | Rank, score, title > section, kind, last updated, boilerplate flag; click a row for the text. Chunks added by step expansion say *expanded step* instead of rank and score. The header counts them and lists the search terms added. Toggle in the sidebar. |
| Raw JSON | The full result, including the exact context sent to the model. |
| Confidence and human review | Greyed placeholder for Steps 5-6. |

With no supported claims the page says so ("this case would go to a human"). Results stay on screen
when you change a sidebar widget; they are replaced only by the next **Ask**.

## Streaming

Pressing **Ask** first clears the previous answer. Then:

1. **Sources found** appears as soon as retrieval ends (title > section for each chunk).
2. The answer builds up claim by claim ("Generating... verifying quotes at the end"); the claim
   being written has a blinking caret. The page refreshes about every 90 ms, not on every token.
   These live texts are **not checked yet**: no citations or quotes until the reply is complete.
3. When the reply is complete it is verified, and the live area is replaced by the final cards
   (citations, quotes, flags, Not covered, Missing information, retrieved chunks).

In compare mode the two modes run one after the other, each in its own column; the second shows
"Waiting..." until its turn. If the model is unreachable the error appears under the sources that
were found. A reply that is not valid JSON is asked for once more; that retry is not streamed. An
answer already in the cache is replayed in small pieces, so it appears almost at once. Restart the
UI (`Ctrl+C`, then `uv run streamlit run demo/app.py`) after updating the code.

## Step sequences and synonyms (hybrid)

Two deterministic helpers, both skipped for basic (the baseline) and both explained in
[`ask.md`](ask.md). **Step expansion** (Procedural questions only / Always / Off) adds the
other numbered steps of a found step (and the section intro), at most 4 chunks, so a procedure is
not cut in half; the context can therefore be longer than the *Chunks (k)* slider. **Expand policy
synonyms** appends document terms for the seller's wording (rules in
`rag/retrieval/synonyms.toml`). The same switches exist on the command line as `--expand` and
`--no-synonyms`.

## Limitations

- One process owns the embedded Qdrant folder: stop the UI before `python -m rag.ingest`, and
  restart the UI afterwards (the index is loaded once).
- Runs are serialised by a lock, so two browser tabs asking at once take turns.
- A model reply takes seconds (a 30B local model: 10-20 s), and the first question also loads the
  embedding model.
- Editing `demo/app.py` while it runs may rebuild the cached resources; restart the UI if you see
  a Qdrant "already accessed" error.
- Needs Streamlit 1.40 or newer. Answers are decision support only; check the cited sources.
