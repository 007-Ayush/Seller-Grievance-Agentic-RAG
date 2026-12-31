"""Project-wide vocabulary: retrieval modes, corpus scopes, expansion modes and the default `k`.

A leaf module (no imports), so the parsing layer, the retrieval code, the CLIs, the eval harness
and the demo can all share it without import cycles. Everything else that lists modes or scopes
(UI labels, argparse choices, settings) is built from, or tested against, these tuples.
"""

# Retrieval modes. `basic` and `hybrid` are the two end-to-end pipelines (Version A and B);
# `dense` and `bm25` are single retrievers that only `rag.search` exposes.
BASIC, HYBRID, DENSE, BM25 = "basic", "hybrid", "dense", "bm25"
MODES = (BASIC, HYBRID)
RETRIEVAL_MODES = (DENSE, BM25, HYBRID, BASIC)
DEFAULT_K = {BASIC: 5, HYBRID: 8}  # chunks retrieved per mode when `k` is not given

# Corpus scopes: a document is `real` or `synthetic`; a search may also ask for `all`.
REAL, SYNTHETIC, ALL = "real", "synthetic", "all"
DOC_SCOPES = (REAL, SYNTHETIC)
SCOPES = (*DOC_SCOPES, ALL)

# Hybrid step expansion: only for how-to questions, for every question, or never.
EXPAND_MODES = ("procedural", "always", "off")
