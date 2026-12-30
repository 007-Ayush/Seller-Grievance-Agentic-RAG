"""One-shot cited answer: retrieved chunks -> numbered context -> LLM -> checked citations.

The model must cite context labels ([C1], [C2], ...) and quote a short verbatim excerpt for every
claim. Afterwards both are checked against the context that was really sent: unknown labels are
dropped; a claim left with no valid citation is flagged `unsupported`; a claim whose quote is not
found (after normalising case, spacing and punctuation) in any cited chunk has
`quote_verified=False`, unless it is found verbatim in other context chunks: then the citation is
repaired deterministically (`citation_corrected`) to those chunks. A claim with no valid label at
all is never repaired: it stays `unsupported`. For table-row chunks, which are rendered as
`[header | value]` cells, a quote cannot be a substring, so it is checked word by word instead
(see `_table_quote_found`).
Flagged claims are kept, so nothing silently looks sourced when it is not. The model writes no
free-text summary: nothing in the answer is unchecked prose.
"""

import json
import re
import unicodedata
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.chunking.models import Chunk
from rag.generation.llm import Delta, LLMProvider, LLMResult, LLMUnavailable
from rag.retrieval.search import Hit
from rag.retrieval.siblings import step_number

PROMPT_DIR = Path(__file__).parent / "prompts"
DEFAULT_PROMPT_VERSION = "answer_v7"
RETRY_NOTE = (
    "\n\nYour previous reply was not valid JSON. "
    "Return valid JSON only, matching the schema, and nothing else."
)
NO_CITATION = "no valid citation"
QUOTE_NOT_FOUND = "quote not found in cited source"
STEP_MISMATCH = "step number does not match the source heading"
_CLAIM_STEP = re.compile(r"^\s*step\s*(\d+)", re.IGNORECASE)  # a claim that starts "Step 2: ..."
_STRINGS = {"type": "array", "items": {"type": "string"}}
VERDICTS = ("yes", "partly", "no")
_SUFFICIENCY = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": _STRINGS,
                    "quote": {"type": "string"},
                },
                "required": ["text", "citations", "quote"],
            },
        },
        "not_covered": _STRINGS,
        "missing_info": _STRINGS,
    },
    "required": ["claims", "not_covered", "missing_info"],
}
# For prompts that ask for a verdict (answer_v7 on): `sufficiency` is the FIRST property, so the
# model decides whether the sources answer the question before it writes any claim. The parser
# still accepts replies without it (answer_v1 to v6 use ANSWER_SCHEMA).
SUFFICIENCY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sufficiency": _SUFFICIENCY, **ANSWER_SCHEMA["properties"]},
    "required": ["sufficiency", *ANSWER_SCHEMA["required"]],
}
_LABEL = re.compile(r"\W*(C\d+)\W*", re.IGNORECASE)  # "C1", "[C1]", "c1" all mean label C1
_NOT_ALNUM = re.compile(r"[\W_]+")
_NUMBER = re.compile(r"[$€£]?\d[\d,]*(?:\.\d+)?%?")  # 5, 5%, $1,200.50
TABLE_WORD_SHARE = 0.9  # share of a table-row quote's content words that must be in the chunk
_STOPWORDS = frozenset(
    "a an the and or of to in is are was were be for on at by with that this it as".split()
)


@dataclass(frozen=True)
class Citation:
    """Where a claim comes from. Real documents have no numbered clauses, so the section path
    (and the FAQ question) is what a reader uses; `clause_ref` is set where the document has one.
    """

    doc_title: str
    section_path: list[str]
    clause_ref: str | None
    last_updated: str | None
    chunk_id: str
    question: str | None = None  # FAQ chunks: the question this chunk answers

    def describe(self) -> str:
        """`Title > Section > Q: question [clause 6(c)] (updated 2026-01-15)`."""
        parts = [self.doc_title, *self.section_path]
        if self.question:
            parts.append(f"Q: {self.question}")
        text = " > ".join(parts)
        if self.clause_ref:
            text += f" [clause {self.clause_ref}]"
        return f"{text} (updated {self.last_updated or 'n/a'})"


@dataclass(frozen=True)
class Claim:
    text: str
    citations: list[Citation]
    quote: str = ""  # verbatim excerpt the model says supports the claim
    unsupported: bool = False  # no valid citation survived the check
    quote_verified: bool = False  # the quote was found in a cited chunk
    step_mismatch: bool = False  # claim says "Step N" but the cited heading has another number
    citation_corrected: bool = False  # the quote was not in the cited chunk(s) but in these ones
    corrected_from: list[Citation] = field(default_factory=list)  # the chunks first cited

    @property
    def warning(self) -> str | None:
        """A separate caution that does NOT count against `claims_supported`."""
        return STEP_MISMATCH if self.step_mismatch else None

    def correction_note(self, numbers: dict[str, int]) -> str | None:
        """A neutral note (not a warning) when the citation was repaired, else None."""
        if not self.citation_corrected:
            return None
        found = ", ".join(f"[{numbers[c.chunk_id]}]" for c in self.citations)
        note = f"citation corrected: quote found in {found}"
        if self.corrected_from:
            was = ", ".join(f"[{numbers[c.chunk_id]}]" for c in self.corrected_from)
            note += f" instead of {was}"
        return note

    @property
    def problem(self) -> str | None:
        """Why the claim is flagged, or None when it has a valid citation and a verified quote."""
        if self.unsupported:
            return NO_CITATION
        return None if self.quote_verified else QUOTE_NOT_FOUND


@dataclass
class Answer:
    claims: list[Claim] = field(default_factory=list)
    not_covered: list[str] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)
    citations_emitted: int = 0  # distinct labels the model cited, valid or not
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False  # every LLM call behind this answer was a cache hit
    error: str | None = None  # set when no valid answer could be produced
    # The model's own verdict on whether the sources answer the question ('yes', 'partly' or
    # 'no'); None for prompts that do not ask for one (answer_v1 to v6).
    sufficiency: str | None = None
    sufficiency_reason: str = ""
    suppressed_claims: int = 0  # claims the model wrote despite saying 'no': dropped, counted

    @property
    def failed(self) -> bool:
        return self.error is not None

    @property
    def claims_total(self) -> int:
        return len(self.claims)

    @property
    def claims_supported(self) -> int:
        """Claims with a valid citation AND a verified quote (an input to the later c3 score)."""
        return sum(claim.problem is None for claim in self.claims)

    @property
    def citations_corrected(self) -> int:
        """Claims whose citation was moved to the chunk that really contains the quote."""
        return sum(claim.citation_corrected for claim in self.claims)

    @property
    def citations_valid_rate(self) -> float:
        """Share of the labels the model cited that really exist in the context."""
        valid = sum(
            len(claim.corrected_from if claim.citation_corrected else claim.citations)
            for claim in self.claims
        )
        if not self.citations_emitted:
            return 0.0 if self.claims else 1.0
        return valid / self.citations_emitted

    def source_numbers(self) -> dict[str, int]:
        """chunk_id -> display number [1], [2], ... in order of first use across the claims."""
        numbers: dict[str, int] = {}
        for claim in self.claims:
            for citation in (*claim.citations, *claim.corrected_from):
                numbers.setdefault(citation.chunk_id, len(numbers) + 1)
        return numbers

    def stats(self) -> dict[str, Any]:
        return {
            "claims_total": self.claims_total,
            "claims_supported": self.claims_supported,
            "citations_corrected": self.citations_corrected,
            "citations_valid_rate": self.citations_valid_rate,
        }


def _context_block(label: str, chunk: Chunk) -> str:
    lines = [f"[{label}] {chunk.doc_title}"]
    if chunk.section_path:
        lines.append(f"Section: {' > '.join(chunk.section_path)}")
    if chunk.clause_ref:
        lines.append(f"Clause: {chunk.clause_ref}")
    lines.append(f"Last updated: {chunk.last_updated or 'unknown'}")
    lines += ["Text:", chunk.text]
    return "\n".join(lines)


def build_context(hits: Sequence[Hit]) -> str:
    """The numbered context exactly as the model sees it ([C1] is the first hit)."""
    blocks = (_context_block(f"C{i}", hit.chunk) for i, hit in enumerate(hits, start=1))
    return "\n\n".join(blocks)


def _faq_question(chunk: Chunk) -> str | None:
    if chunk.kind != "faq":
        return None
    first_line = chunk.text.split("\n", 1)[0]
    return first_line.removeprefix("Q:").strip() or None


def _citation(chunk: Chunk) -> Citation:
    return Citation(
        doc_title=chunk.doc_title,
        section_path=list(chunk.section_path),
        clause_ref=chunk.clause_ref,
        last_updated=chunk.last_updated,
        chunk_id=chunk.chunk_id,
        question=_faq_question(chunk),
    )


def _parse(text: str) -> dict[str, Any]:
    """The reply as a dict with the expected top-level shape; ValueError when it is not."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    if not isinstance(data.get("claims"), list):
        raise ValueError("reply lacks `claims`")
    return data


def _strings(value: Any) -> list[str]:
    items = value if isinstance(value, list) else []
    return [str(item).strip() for item in items if str(item).strip()]


def normalise_quote_text(text: str) -> str:
    """Lowercase, curly quotes and other unicode forms unified, punctuation and spacing dropped."""
    folded = unicodedata.normalize("NFKC", text).lower()
    return _NOT_ALNUM.sub(" ", folded).strip()


def _table_quote_found(quote: str, chunk: Chunk) -> bool:
    """Cell-wise check for a table-row chunk (`[header | value] ...`).

    A faithful quote of a cell value cannot be a substring of the rendered row, so instead: at
    least `TABLE_WORD_SHARE` of the quote's content words (stopwords ignored) occur in the row
    text, AND every number, percentage or currency amount in the quote occurs in the row.
    """
    words = [w for w in normalise_quote_text(quote).split() if w not in _STOPWORDS]
    if not words:
        return False
    row_words = set(normalise_quote_text(chunk.text).split())
    if sum(word in row_words for word in words) / len(words) < TABLE_WORD_SHARE:
        return False
    row_numbers = _numbers(chunk.text)
    return all(number in row_numbers for number in _numbers(quote))


def _numbers(text: str) -> set[str]:
    folded = unicodedata.normalize("NFKC", text)
    return {token.replace(",", "") for token in _NUMBER.findall(folded)}


def quote_found(quote: str, chunks: list[Chunk]) -> bool:
    """True when the quote is supported by any of the chunks.

    Table rows use the cell-wise check; every other kind needs the normalised quote to be a
    substring of the chunk's normalised text.
    """
    needle = normalise_quote_text(quote)
    if not needle:
        return False
    for chunk in chunks:
        if chunk.kind == "table_row":
            if _table_quote_found(quote, chunk):
                return True
        elif needle in normalise_quote_text(chunk.text):
            return True
    return False


def _step_mismatch(text: str, cited_chunks: list[Chunk]) -> bool:
    """True when `text` starts "Step N" and no cited chunk's heading is "Step N"."""
    match = _CLAIM_STEP.match(text)
    if match is None or not cited_chunks:
        return False  # not a step claim, or already flagged as unsupported
    return int(match.group(1)) not in {step_number(chunk) for chunk in cited_chunks}


def _labels_containing(quote: str, chunks: dict[str, Chunk], *, exclude: list[str]) -> list[str]:
    """Labels of the context chunks (other than `exclude`) that support the quote, in order."""
    return [
        label
        for label, chunk in chunks.items()
        if label not in exclude and quote_found(quote, [chunk])
    ]


def _claims(raw_claims: list[Any], chunks: dict[str, Chunk]) -> tuple[list[Claim], int]:
    """(checked claims, number of distinct labels the model cited, valid or not)."""
    claims: list[Claim] = []
    emitted = 0
    for raw in raw_claims:
        if not isinstance(raw, dict) or not str(raw.get("text", "")).strip():
            continue
        cited_labels: list[str] = []
        for cited in _strings(raw.get("citations")):
            match = _LABEL.fullmatch(cited)
            label = match.group(1).upper() if match else cited
            if label not in cited_labels:
                cited_labels.append(label)
        emitted += len(cited_labels)
        labels = [label for label in cited_labels if label in chunks]
        quote = str(raw.get("quote", "")).strip()
        text = str(raw["text"]).strip()
        verified = quote_found(quote, [chunks[label] for label in labels])
        corrected_from: list[Citation] = []
        corrected = False
        if labels and not verified:  # cited the wrong chunk? look in all the others
            elsewhere = _labels_containing(quote, chunks, exclude=labels)
            if elsewhere:
                corrected_from = [_citation(chunks[label]) for label in labels]
                labels, verified, corrected = elsewhere, True, True
        cited_chunks = [chunks[label] for label in labels]
        claims.append(
            Claim(
                text,
                [_citation(chunk) for chunk in cited_chunks],
                quote=quote,
                unsupported=not labels,
                quote_verified=verified,
                step_mismatch=_step_mismatch(text, cited_chunks),
                citation_corrected=corrected,
                corrected_from=corrected_from,
            )
        )
    return claims, emitted


def _usage(results: list[LLMResult]) -> dict[str, Any]:
    return {
        "model": results[-1].model,
        "prompt_tokens": sum(r.prompt_tokens for r in results),
        "completion_tokens": sum(r.completion_tokens for r in results),
        "latency_s": sum(r.latency_s for r in results),
        "cached": all(r.cached for r in results),
    }


def load_prompt(version: str = DEFAULT_PROMPT_VERSION) -> str:
    """The system prompt stored in `prompts/<version>.md`."""
    path = PROMPT_DIR / f"{version}.md"
    if not path.is_file():
        raise ValueError(f"unknown prompt version {version!r}: no file {path}")
    return path.read_text(encoding="utf-8")


def schema_for(system: str) -> dict[str, Any]:
    """The reply schema that matches a system prompt: with `sufficiency` when the prompt asks."""
    return SUFFICIENCY_SCHEMA if "sufficiency" in system else ANSWER_SCHEMA


def _verdict(data: dict[str, Any]) -> tuple[str | None, str]:
    """(verdict, reason) of an optional `sufficiency` object; (None, '') when absent or unusable."""
    raw = data.get("sufficiency")
    if not isinstance(raw, dict):
        return None, ""
    verdict = str(raw.get("verdict", "")).strip().lower()
    return (verdict, str(raw.get("reason", "")).strip()) if verdict in VERDICTS else (None, "")


def _answer_from_reply(
    text: str,
    chunks: dict[str, Chunk],
    results: list[LLMResult],
    apply_sufficiency: bool = True,
) -> Answer | None:
    """The checked `Answer` for one reply, or None when the reply is not usable JSON.

    A verdict 'no' with `apply_sufficiency` means the sources do not answer the question, so any
    claims and questions to the seller the model wrote anyway are dropped (the claims counted in
    `suppressed_claims`). Without it the verdict is only recorded.
    """
    try:
        data = _parse(text)
    except ValueError:  # includes json.JSONDecodeError
        return None
    claims, emitted = _claims(data["claims"], chunks)
    verdict, reason = _verdict(data)
    missing_info = _strings(data.get("missing_info"))
    suppressed = 0
    if verdict == "no" and apply_sufficiency:
        suppressed, claims, missing_info = len(claims), [], []
    return Answer(
        claims=claims,
        not_covered=_strings(data.get("not_covered")),
        missing_info=missing_info,
        citations_emitted=emitted,
        sufficiency=verdict,
        sufficiency_reason=reason,
        suppressed_claims=suppressed,
        **_usage(results),
    )


def _stream_reply(
    llm: LLMProvider, system: str, user: str, model: str | None
) -> Generator[tuple[str, Any], None, LLMResult]:
    """Yield ('delta', text) for each piece of one streamed reply; return the complete result."""
    result: LLMResult | None = None
    schema = schema_for(system)
    for event in llm.stream(system, user, model=model, schema=schema, temperature=0.0):
        if isinstance(event, Delta):
            yield ("delta", event.text)
        else:
            result = event.result
    if result is None:
        raise LLMUnavailable("the model stream ended without a complete reply")
    return result


def _interpretation_block(interpretations: Sequence[str], ambiguous: bool) -> str:
    """One line (plus a blank line) on how the seller's wording was read; '' when nothing was."""
    if not interpretations:
        return ""
    line = f"Interpretation of the seller's wording: {'; '.join(interpretations)}."
    if ambiguous:
        line += (
            " If the question is ambiguous, state this interpretation in `not_covered` "
            "and say what the sources do not cover for the other meaning."
        )
    return line + "\n\n"


def answer_case_stream(
    case_text: str,
    hits: Sequence[Hit],
    llm: LLMProvider,
    *,
    max_context_chunks: int = 8,
    model: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    interpretations: Sequence[str] = (),
    ambiguous: bool = False,
    apply_sufficiency: bool = True,
) -> Iterator[tuple[str, Any]]:
    """Answer `case_text` from the first `max_context_chunks` hits, with checked citations.

    `interpretations` are notes on how the seller's wording was read (synonym rules); they go to
    the model as one extra line, with a short instruction when `ambiguous`. `apply_sufficiency`:
    a model verdict 'no' drops the claims (see `_answer_from_reply`).

    Yields ('delta', text) while the model writes, then ('done', Answer). An unparseable reply is
    retried once (temperature 0, same prompt plus a short note; not streamed, announced by a
    ('retry', None) event); if that fails too, the final `Answer` has `error` set and nothing else.
    The last event is always 'done'.
    """
    used = list(hits[:max_context_chunks])
    if not used:
        yield ("done", Answer(error="no retrieved context to answer from"))
        return
    chunks = {f"C{i}": hit.chunk for i, hit in enumerate(used, start=1)}
    system = load_prompt(prompt_version)
    user = (
        f"CASE:\n{case_text.strip()}\n\n"
        f"{_interpretation_block(interpretations, ambiguous)}"
        f"CONTEXT:\n{build_context(used)}"
    )
    results: list[LLMResult] = []
    for attempt, prompt in enumerate((user, user + RETRY_NOTE)):
        if attempt == 0:
            result = yield from _stream_reply(llm, system, prompt, model)
        else:
            yield ("retry", None)
            result = llm.complete(
                system, prompt, model=model, schema=schema_for(system), temperature=0.0
            )
        results.append(result)
        answer = _answer_from_reply(result.text, chunks, results, apply_sufficiency)
        if answer is not None:
            yield ("done", answer)
            return
    error = (
        "the model did not return valid JSON twice in a row "
        "(if replies look cut off, raise LLM_MAX_TOKENS)"
    )
    yield ("done", Answer(error=error, **_usage(results)))


def answer_case(
    case_text: str,
    hits: Sequence[Hit],
    llm: LLMProvider,
    *,
    max_context_chunks: int = 8,
    model: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    interpretations: Sequence[str] = (),
    ambiguous: bool = False,
    apply_sufficiency: bool = True,
) -> Answer:
    """Answer `case_text` in one go: the last event of `answer_case_stream`."""
    answer = Answer(error="no answer was produced")
    for kind, payload in answer_case_stream(
        case_text,
        hits,
        llm,
        max_context_chunks=max_context_chunks,
        model=model,
        prompt_version=prompt_version,
        interpretations=interpretations,
        ambiguous=ambiguous,
        apply_sufficiency=apply_sufficiency,
    ):
        if kind == "done":
            answer = payload
    return answer
