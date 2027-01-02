"""A second opinion on a case's issue type, for the label-review tool (`--propose`).

ONE temperature-0 call per case, JSON constrained to the issue classes, through the LLM provider
the rest of the project uses (`rag.generation.get_llm`). That provider is wrapped in the reply
cache, so asking again for the same question costs nothing: the cache key already contains the
prompt, the schema and the temperature. The model sees only the QUESTION (never the expected
documents or the current label), so its opinion is independent of the guess it is checked against.
"""

import json
from typing import Any

from rag.agents.constants import ISSUE_TYPE_DESCRIPTIONS, ISSUE_TYPES

SYSTEM_PROMPT = (
    "You label questions that sellers on an online marketplace ask about marketplace policies. "
    "Choose exactly one class for the question.\n\nClasses:\n"
    + "\n".join(f"- {name}: {text}" for name, text in ISSUE_TYPE_DESCRIPTIONS.items())
    + '\n\nAnswer with JSON only: {"issue_type": "<class>"}.'
)
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"issue_type": {"type": "string", "enum": list(ISSUE_TYPES)}},
    "required": ["issue_type"],
}


def parse_label(text: str) -> str | None:
    """The class named in a reply, or None for anything that is not our JSON shape."""
    try:
        label = json.loads(text).get("issue_type")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in ISSUE_TYPES else None


def propose_label(llm: Any, question: str) -> str | None:
    """The class the model picks for `question`, or None when its reply is unusable.

    `llm` is anything with the `LLMProvider.complete` shape (a `CachedLLM`, or a fake in tests).
    A malformed reply is a "no opinion", not an error: the owner decides anyway.
    """
    result = llm.complete(SYSTEM_PROMPT, question, schema=SCHEMA, temperature=0.0)
    return parse_label(result.text)


def cached_label(llm: Any, question: str) -> str | None:
    """The class an EARLIER `propose_label` run stored for `question`; never calls the model.

    Same prompt, schema and temperature as `propose_label`, so it hits the same cache entry.
    A question nobody asked yet gives None (the review tool shows "(none)").
    """
    result = llm.peek(SYSTEM_PROMPT, question, schema=SCHEMA, temperature=0.0)
    return None if result is None else parse_label(result.text)
