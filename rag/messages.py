"""Wording that the CLI (`rag.ask`) and the demo both show, defined once so they cannot drift.

Same pattern as `rag.floor` (relevance-floor strings) and `rag.gate.NOT_COVERED_NOTE`: each
front end composes its own sentence around these pieces (the CLI prints plain lines, the demo
adds Markdown and explanations), but the titles and headings come from here.
"""

ABSTAINED = "Abstained"
WEAK_EVIDENCE = "weak evidence"  # why the confidence gate abstained (`rag.gate.decide`)
SOURCES_DO_NOT_ANSWER = "the sources do not answer this question"  # the model's own 'no'
CLOSEST_LOW_CONFIDENCE = "Closest documents (low confidence)"  # shown for a gated question
NOT_COVERED_TITLE = "Not covered"
MISSING_INFO_TITLE = "Missing information"
VERDICT_QUESTION = "Do the sources answer it?"  # the model's sufficiency verdict follows
