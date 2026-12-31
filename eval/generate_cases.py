"""`python -m eval.generate_cases [--n N] [--partial N] [--abstain N]`: draft golden cases.

Chunks are sampled round-robin across documents (so every document family is covered) and the
LLM writes one realistic first-person seller question per chunk (`--n`, answerable). `--partial`
drafts in-scope questions that leave out a key seller fact (expected outcome partial, located by
document only); `--abstain` drafts out-of-scope questions in seven clean kinds (general
business/legal/tax/payroll advice, shipping carriers, other marketplaces, in-store retail, stock
and finance, unrelated tech, general knowledge): no part of an abstain question may be answerable
from seller-policy documents,
and a question that mixes an in-scope policy topic with an out-of-scope detail belongs to
`--partial` instead. With none of the three flags the
default is 30 answerable, 4 partial and 6 out-of-scope; with any of them, the unnamed kinds are 0.
Near-identical questions (word-set Jaccard >= 0.8, also against the existing golden set, the
drafts and the unrelated probes in `eval/probes_unrelated.jsonl`) are dropped. Drafts go to
`eval/drafts.jsonl` (gitignored, unreviewed) together with the source chunk text (`source_text`,
used by the text-overlap metric): both are derived from real documents, so they never leave your
machine. This script never prompts. Review them with `python -m eval.review`. Only a summary is
printed.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from eval.golden import (
    ABSTAIN,
    ANSWER,
    DRAFTS_PATH,
    GOLDEN_PATH,
    HOLDOUT,
    HOLDOUT2,
    LOCAL_PATH,
    PARTIAL,
    SPLITS,
    Case,
    Locator,
    guess_issue_type,
    load_cases,
    split_for,
    write_cases,
)
from eval.metrics import tokens
from eval.probes import load_probes
from rag.chunking.models import Chunk
from rag.constants import REAL
from rag.generation import LLMProvider, LLMUnavailable, get_llm
from rag.retrieval.index import IndexProblem, load_index
from rag.settings import RagSettings, get_settings

MIN_TOKENS = 25  # shorter chunks are headings or fragments, not worth a question
DEFAULT_N, DEFAULT_PARTIAL, DEFAULT_ABSTAIN = 30, 4, 6  # used when no count flag is given
DUPLICATE_JACCARD = 0.8  # word-set overlap at which two questions count as the same
MAX_PER_CALL = 8  # out-of-scope questions asked for in one LLM call
TOP_UP_ROUNDS = 4  # extra calls per kind when duplicates or unusable replies leave a shortfall
MAX_QUESTION_CHARS = 300
COPIED_WORDS = 8  # a question sharing this many consecutive words with its chunk quotes the text
TEMPERATURE = 0.7
FRESH_SPLITS = (HOLDOUT, HOLDOUT2)  # splits that must come from passages no case used

_STYLE = (
    "Write in the first person, in the plain, slightly informal words a real seller would use. "
    "Do not quote the text, do not mention 'the policy', 'the document' or 'the text'. "
    'Reply with JSON only: {"question": "..."}'
)
ANSWER_SYSTEM = (
    "You write realistic questions that marketplace sellers send to support. Given a passage from "
    "a seller policy document, write ONE question or grievance that this passage answers. " + _STYLE
)
PARTIAL_SYSTEM = (
    "You write realistic questions that marketplace sellers send to support. Given a passage from "
    "a seller policy document, write ONE question on the passage's topic that it can only answer "
    "partly, because the seller leaves out a key fact about their own situation (for example which "
    "fulfilment method, what reason they were given, or when it happened). Do not state that "
    "fact. " + _STYLE
)
OUT_OF_SCOPE_SYSTEM = (
    "You write realistic questions that marketplace sellers send to support. Write {n} different "
    "questions about {kind}, for example {examples}. The seller policy documents whose titles the "
    "user lists do NOT answer these questions. RULES: no part of a question may be answerable "
    "from seller-policy documents (account suspension, appeals, performance standards, fees, "
    "prohibited products, returns and disputes on the marketplace); never combine such a policy "
    "topic with an unrelated detail; each question is entirely about the stated topic. Vary "
    "topic, length and wording; first person, plain words. "
    'Reply with JSON only: {{"questions": ["...", "..."]}}'
)
OUT_OF_SCOPE_KINDS = (
    (
        "general business, legal, tax or payroll advice",
        "how to register a company, how to file sales tax in a state, how to pay employees, "
        "whether to hire an accountant",
    ),
    (
        "shipping carriers",
        "a carrier's rates, a parcel that a carrier lost, how to schedule a pickup, carrier "
        "packaging rules",
    ),
    (
        "other marketplaces",
        "a competitor marketplace's fees, listing rules or seller support",
    ),
    (
        "in-store retail questions",
        "store opening hours, returning an item bought in a physical store, gift cards, "
        "a store price match",
    ),
    (
        "stock and finance",
        "a company's share price, dividends, how to invest, whether to buy a stock",
    ),
    (
        "unrelated technology",
        "fixing a phone or laptop, programming, wifi problems, choosing a camera",
    ),
    (
        "general knowledge",
        "geography, history, science, sports, cooking, animals, travel",
    ),
)
_QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
}
_QUESTIONS_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}
_WORD = re.compile(r"[a-z0-9']+")
_BANNED = ("the policy states", "according to the", "the document says")
_META_PHRASES = (
    "not covered",
    "not listed",
    "not mentioned",
    "isn't listed",
    "isn't covered",
    "isn't mentioned",
    "doesn't list",
    "doesn't clarify",
    "doesn't mention",
    "doesn't cover",
    "doesn't say",
    "policy document",
    "the document",
    "policy says",
    "policy states",
    "policy lists",
    "in the wfs",
    "fee schedule",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.generate_cases", description=__doc__)
    parser.add_argument("--n", type=int, default=None, help="answerable drafts (default 30)")
    parser.add_argument("--partial", type=int, default=None, help="partial drafts (default 4)")
    parser.add_argument("--abstain", type=int, default=None, help="out-of-scope drafts (default 6)")
    parser.add_argument("--seed", type=int, default=7, help="sampling and LLM seed")
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help="put every draft in this split (default: dev/test from the id). 'holdout' and "
        "'holdout2' also skip chunks that already seeded a case",
    )
    return parser


def eligible(chunk: Chunk) -> bool:
    return chunk.scope == REAL and not chunk.boilerplate and chunk.token_count >= MIN_TOKENS


def sample_chunks(chunks: list[Chunk], n: int, rng: random.Random) -> list[Chunk]:
    """`n` chunks taken round-robin across documents, in a seeded random order."""
    pools: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if eligible(chunk):
            pools.setdefault(chunk.doc_id, []).append(chunk)
    docs = sorted(pools)
    rng.shuffle(docs)
    for doc in docs:
        rng.shuffle(pools[doc])
    picked: list[Chunk] = []
    while len(picked) < n and any(pools.values()):
        for doc in docs:
            if pools[doc] and len(picked) < n:
                picked.append(pools[doc].pop())
    return picked


def copies_text(question: str, source: str) -> bool:
    """True when the question repeats `COPIED_WORDS` consecutive words of the source text."""
    words = _WORD.findall(question.lower())
    text = " ".join(_WORD.findall(source.lower()))
    return any(
        " ".join(words[start : start + COPIED_WORDS]) in text
        for start in range(len(words) - COPIED_WORDS + 1)
    )


def usable(question: str, source: str = "") -> bool:
    lowered = question.lower()
    if not 15 <= len(question) <= MAX_QUESTION_CHARS or any(b in lowered for b in _BANNED):
        return False
    return not (source and copies_text(question, source))


def _chunk_prompt(chunk: Chunk) -> str:
    where = " > ".join([chunk.doc_title, *chunk.section_path])
    return f"PASSAGE ({where}):\n{chunk.text}"


def _ask_json(
    llm: LLMProvider,
    settings: RagSettings,
    system: str,
    user: str,
    schema: dict[str, Any],
    seed: int,
) -> Any:
    """One structured LLM call (temperature > 0, so never cached); {} for an unusable reply."""
    result = llm.complete(
        system,
        user,
        model=settings.llm_model_main,
        schema=schema,
        temperature=TEMPERATURE,
        seed=seed,
    )
    try:
        return json.loads(result.text)
    except json.JSONDecodeError:
        return {}


def make_case(question: str, outcome: str, chunk: Chunk | None) -> Case:
    """A draft case; the id is a stable hash of the question and its source chunk."""
    key = f"{chunk.chunk_id if chunk else 'out-of-scope'}|{outcome}|{question}"
    case_id = "draft-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    locators: list[Locator] = []
    issue = "other"
    if chunk:
        # a partial question lacks a fact, so any section of the document family may answer it
        section = chunk.section_path[-1] if chunk.section_path and outcome != PARTIAL else None
        locators = [Locator(chunk.doc_id, section)]
        issue = guess_issue_type(chunk.doc_id)
    notes = {
        ANSWER: "Drafted from one chunk; check that it is answerable.",
        PARTIAL: "Drafted with a key seller fact missing.",
        ABSTAIN: "Drafted as out of scope.",
    }[outcome]
    return Case(
        id=case_id,
        question=question.strip(),
        expected_outcome=outcome,
        expected_issue_type=issue,
        expected_sections=locators,
        notes=notes,
        source="llm_draft",
        split=split_for(case_id),
        reviewed=False,
        source_chunk_id=chunk.chunk_id if chunk else None,
        source_text=chunk.text if chunk else None,  # local only: drafts are gitignored
    )


class QuestionFilter:
    """Remembers the questions seen so far and rejects near-identical ones (word-set Jaccard)."""

    def __init__(self, existing: Iterable[str] = ()) -> None:
        self._seen = [tokens(question) for question in existing]
        self.dropped = 0

    def accept(self, question: str) -> bool:
        words = tokens(question)
        for old in self._seen:
            union = words | old
            if union and len(words & old) / len(union) >= DUPLICATE_JACCARD:
                self.dropped += 1
                return False
        self._seen.append(words)
        return True


def draft_from_chunks(
    llm: LLMProvider,
    settings: RagSettings,
    chunks: list[Chunk],
    system: str,
    outcome: str,
    seed: int,
    questions: QuestionFilter,
) -> tuple[list[Case], int]:
    """(drafts, number of unusable replies skipped) for one prompt kind."""
    drafts: list[Case] = []
    skipped = 0
    for offset, chunk in enumerate(chunks):
        prompt = _chunk_prompt(chunk)
        data = _ask_json(llm, settings, system, prompt, _QUESTION_SCHEMA, seed + offset)
        question = str(data.get("question", "")).strip() if isinstance(data, dict) else ""
        if usable(question, chunk.text):
            if questions.accept(question):
                drafts.append(make_case(question, outcome, chunk))
        else:
            skipped += 1
    return drafts, skipped


def refers_to_documents(text: str, titles: Iterable[str]) -> bool:
    """True when an out-of-scope question names a policy document or says what the documents lack.

    A real seller does not know the document titles, and naming them makes a question look
    covered to retrieval, so such drafts are not realistic out-of-scope cases.
    """
    lowered = text.lower().replace("\u2019", "'")
    if any(phrase in lowered for phrase in _META_PHRASES):
        return True
    names = {name.lower() for title in titles for name in (title, title.split(":")[0])}
    return any(len(name) >= 12 and name in lowered for name in names)


def draft_out_of_scope(
    llm: LLMProvider,
    settings: RagSettings,
    titles: list[str],
    count: int,
    seed: int,
    questions: QuestionFilter,
) -> list[Case]:
    """`count` out-of-scope drafts, split evenly over the kinds, asked for in small batches.

    Duplicates and unusable replies leave a shortfall, so each kind gets a few top-up calls.
    """
    user = "Document titles:\n" + "\n".join(f"- {title}" for title in titles)
    drafts: list[Case] = []
    kinds = len(OUT_OF_SCOPE_KINDS)
    for number, (kind, examples) in enumerate(OUT_OF_SCOPE_KINDS):
        target = count // kinds + (number < count % kinds)
        got: list[Case] = []
        for attempt in range(1 + TOP_UP_ROUNDS):
            missing = target - len(got)
            if missing <= 0:
                break
            system = OUT_OF_SCOPE_SYSTEM.format(
                n=min(MAX_PER_CALL, missing + 2), kind=kind, examples=examples
            )
            data = _ask_json(
                llm, settings, system, user, _QUESTIONS_SCHEMA, seed + 100 * number + attempt
            )
            found = data.get("questions", []) if isinstance(data, dict) else []
            for text in (str(item).strip() for item in found):
                if len(got) < target and usable(text) and not refers_to_documents(text, titles):
                    if questions.accept(text):
                        got.append(make_case(text, ABSTAIN, None))
        drafts += got
    return drafts


def counts_from(args: argparse.Namespace) -> tuple[int, int, int]:
    """(answerable, partial, out-of-scope) counts: the defaults only when no flag was given."""
    given = (args.n, args.partial, args.abstain)
    if all(value is None for value in given):
        return DEFAULT_N, DEFAULT_PARTIAL, DEFAULT_ABSTAIN
    n, partial, abstain = (value or 0 for value in given)
    return n, partial, abstain


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    n, partial_count, abstain_count = counts_from(args)
    settings = get_settings()
    try:
        index = load_index(settings)
        llm = get_llm(settings)
        known_cases = load_cases(GOLDEN_PATH, LOCAL_PATH, DRAFTS_PATH)
        probes = load_probes()
    except (IndexProblem, LLMUnavailable, NotImplementedError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    seen = [case.question for case in known_cases] + [probe.question for probe in probes]
    questions = QuestionFilter(seen)
    known = {case.id for case in known_cases}
    fresh_chunks = index.chunks
    if args.split in FRESH_SPLITS:  # new source passages only: a holdout must be a fresh sample
        used = {case.source_text for case in known_cases if case.source_text}
        fresh_chunks = [chunk for chunk in index.chunks if chunk.text not in used]
    sampled = sample_chunks(fresh_chunks, n + partial_count, random.Random(args.seed))
    titles = sorted({chunk.doc_title for chunk in index.chunks if chunk.scope == REAL})
    try:
        answer, skipped_a = draft_from_chunks(
            llm, settings, sampled[:n], ANSWER_SYSTEM, ANSWER, args.seed, questions
        )
        partial, skipped_p = draft_from_chunks(
            llm, settings, sampled[n:], PARTIAL_SYSTEM, PARTIAL, args.seed + 1000, questions
        )
        abstain = draft_out_of_scope(
            llm, settings, titles, abstain_count, args.seed + 2000, questions
        )
    except LLMUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    fresh = [case for case in [*answer, *partial, *abstain] if case.id not in known]
    if args.split:
        fresh = [replace(case, split=args.split) for case in fresh]
    write_cases(DRAFTS_PATH, fresh, append=True)
    print(
        f"Drafts written to {DRAFTS_PATH.name}: {len(answer)} answer, {len(partial)} partial, "
        f"{len(abstain)} out-of-scope ({len(fresh)} new, {skipped_a + skipped_p} unusable "
        f"replies skipped, {questions.dropped} near-duplicates dropped).\n"
        "Next: python -m eval.review"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
