"""Evaluation metrics as pure functions: no index, no LLM, no files (so they are easy to test).

Vocabulary:
- A `Locator` (defined in `eval.golden`, it is part of the case schema) says where an answer
  should come from: a document substring and, optionally, a
  section substring (titles and headings only, never policy text).
- A `Place` says where a retrieved chunk or a cited chunk really is.
- A locator MATCHES a place when its doc text is in the place's doc_id or doc_title AND (no section
  given, or the section text is in the joined section path), all case-insensitive.

Three matching levels (see docs/evaluation.md):
- DOCUMENT level: `doc_level(locators)` keeps only the (distinct) documents, so the normal
  functions below score "right document". Works for every chunking, fixed chunks included.
- SECTION level: the locators as written. Fixed chunks have no section path, so this level is
  not defined for them; the runner reports it as n/a instead of a misleading 0.
- TEXT OVERLAP: a hit counts when it shares enough words with the source chunk a case was drafted
  from (`overlap_hit`), independent of any section names.
"""

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any

from eval.golden import ABSTAIN, ANSWER, HUMAN, PARTIAL, Locator
from rag.constants import BASIC

ABSTAIN_LIKE = (ABSTAIN, HUMAN)  # expected outcomes that mean "give no answer"
ANSWERABLE = (ANSWER, PARTIAL)  # expected outcomes that mean "give an answer"
OVERLAP_THRESHOLD = 0.5
FIXED_CHUNK_MODES = (BASIC,)  # modes whose chunks have no section path
_WORD = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class Place:
    doc_id: str
    doc_title: str
    section_path: tuple[str, ...] = ()


def matches(locator: Locator, place: Place) -> bool:
    doc = locator.doc.lower()
    if doc not in place.doc_id.lower() and doc not in place.doc_title.lower():
        return False
    if not locator.section:
        return True
    return locator.section.lower() in " > ".join(place.section_path).lower()


def doc_level(locators: Sequence[Locator]) -> list[Locator]:
    """The same expectations at document level: sections dropped, each document once."""
    return list(dict.fromkeys(Locator(locator.doc) for locator in locators))


def _any_match(locators: Sequence[Locator], place: Place) -> bool:
    return any(matches(locator, place) for locator in locators)


def recall(
    locators: Sequence[Locator], places: Sequence[Place], k: int | None = None
) -> float | None:
    """Share of the locators matched by at least one of the first `k` places (None = all).

    None when the case has no expected locators (it is then left out of the average).
    """
    if not locators:
        return None
    top = places if k is None else places[:k]
    found = sum(any(matches(locator, place) for place in top) for locator in locators)
    return found / len(locators)


def first_match_rank(locators: Sequence[Locator], places: Sequence[Place]) -> int | None:
    """1-based rank of the first place that matches any locator, or None."""
    for rank, place in enumerate(places, start=1):
        if _any_match(locators, place):
            return rank
    return None


def reciprocal_rank(locators: Sequence[Locator], places: Sequence[Place]) -> float | None:
    """1/rank of the first matching place; 0.0 when none matches; None without locators."""
    if not locators:
        return None
    rank = first_match_rank(locators, places)
    return 1 / rank if rank else 0.0


def citation_precision(locators: Sequence[Locator], cited: Sequence[Place]) -> float | None:
    """Share of the distinct cited chunks that match an expected locator.

    None without locators or without citations (nothing was cited, so nothing can be precise).
    """
    if not locators or not cited:
        return None
    return sum(_any_match(locators, place) for place in cited) / len(cited)


def citation_recall(locators: Sequence[Locator], cited: Sequence[Place]) -> float | None:
    """Share of the expected locators matched by a cited chunk (0.0 when nothing was cited)."""
    return recall(locators, cited)


def trap_hit(must_not_cite: Sequence[Locator], cited: Sequence[Place]) -> bool | None:
    """True when a chunk that must not be cited was cited; None for cases without traps."""
    if not must_not_cite:
        return None
    return any(_any_match(must_not_cite, place) for place in cited)


def doc_precision_at_context(locators: Sequence[Locator], context: Sequence[Place]) -> float | None:
    """Share of the context chunks (what the LLM would see) that come from an expected document.

    Document level: sections are ignored. Duplicates count (two chunks of one right document are
    two right chunks): it measures how much of the prompt is on topic. None without expected
    documents (nothing to be precise about) or without context.
    """
    docs = doc_level(locators)
    if not docs or not context:
        return None
    return sum(_any_match(docs, place) for place in context) / len(context)


def doc_recall_at_context(locators: Sequence[Locator], context: Sequence[Place]) -> float | None:
    """Share of the expected documents that appear anywhere in the context (None: no locators)."""
    return recall(doc_level(locators), context)


def routing_recall(locators: Sequence[Locator], routed_docs: Sequence[Place]) -> float | None:
    """Share of the expected documents that lie inside the routed family set.

    `routed_docs` are the documents of the routed families (not retrieved chunks): this asks
    whether routing even ALLOWED the right document, before search has a chance to find it. A
    value below 1 is a hard ceiling on what any routed search can recall.
    """
    return recall(doc_level(locators), routed_docs)


def paired_comparison(
    before: Sequence[float | None], after: Sequence[float | None], tolerance: float = 1e-9
) -> dict[str, int]:
    """Cases where `after` is better / worse / unchanged than `before`, matched by position.

    A pair with a missing value on either side is left out (`n` counts the pairs used). Paired
    counts say more than two averages: "+4 points" from one big win and "+4 points" from ten
    small wins are different stories.
    """
    if len(before) != len(after):
        raise ValueError("paired_comparison needs two sequences of the same length")
    pairs = [(b, a) for b, a in zip(before, after, strict=True) if b is not None and a is not None]
    return {
        "better": sum(a - b > tolerance for b, a in pairs),
        "worse": sum(b - a > tolerance for b, a in pairs),
        "unchanged": sum(abs(a - b) <= tolerance for b, a in pairs),
        "n": len(pairs),
    }


def tokens(text: str) -> set[str]:
    """Lowercase word set (no stopword list: it is only used to compare two texts)."""
    return set(_WORD.findall(text.lower()))


def token_overlap(source: str, candidate: str) -> float:
    """Share of the source's distinct words that also occur in the candidate."""
    wanted = tokens(source)
    return len(wanted & tokens(candidate)) / len(wanted) if wanted else 0.0


def overlap_hit(
    source_text: str | None, hit_texts: Sequence[str], threshold: float = OVERLAP_THRESHOLD
) -> float | None:
    """1.0 when a hit shares at least `threshold` of the source's words, else 0.0.

    None without a source text (the case then does not take part in this metric).
    """
    if not source_text:
        return None
    return float(any(token_overlap(source_text, text) >= threshold for text in hit_texts))


def predict_outcome(claims: int, not_covered: int) -> str:
    """'abstain' without claims, 'partial' with claims and gaps, else 'answer'."""
    if claims == 0:
        return ABSTAIN
    return PARTIAL if not_covered else ANSWER


def outcome_correct(expected: str, predicted: str) -> bool:
    """`human` counts as `abstain` (a person takes over, so no answer is expected)."""
    return (ABSTAIN if expected == HUMAN else expected) == predicted


@dataclass
class CaseScore:
    """Everything measured for one case in one mode (generation fields are None without an LLM).

    Section-level fields stay None for fixed chunks; fields that do not apply to a case
    (for example recall without expected sections) are None and left out of the averages.
    """

    case_id: str
    expected: str
    predicted: str | None = None
    # retrieval, document level
    doc_rank: int | None = None
    doc_recall5: float | None = None
    doc_recall_context: float | None = None
    doc_rr: float | None = None
    # retrieval, section level (None for fixed chunks)
    first_rank: int | None = None
    recall5: float | None = None
    recall_context: float | None = None
    rr: float | None = None
    # retrieval, text overlap with the source chunk
    overlap5: float | None = None
    # generation
    doc_cit_precision: float | None = None
    doc_cit_recall: float | None = None
    cit_precision: float | None = None
    cit_recall: float | None = None
    claims: int | None = None
    verified: int | None = None
    flagged: bool | None = None  # an answered case that lists not_covered or missing_info
    trap: bool | None = None
    # confidence gate (hybrid only; None for basic and for runs without the gate)
    gated: bool | None = None  # the gate abstained, so the LLM was not (to be) called
    # relevance floor (basic and hybrid; None when the floor was off): nothing retrieved, no LLM
    floor_blocked: bool | None = None
    # the model's own verdict on the sources (prompts from answer_v7 on; None without one)
    sufficiency: str | None = None
    suppressed: int | None = None  # claims dropped because the verdict was 'no'
    # operational
    latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool | None = None
    corrected: int | None = None
    flags: str = ""
    error: str | None = None


def mean(values: Iterable[float | None]) -> float | None:
    found = [value for value in values if value is not None]
    return sum(found) / len(found) if found else None


def _average(values: Iterable[float | None]) -> tuple[float | None, int]:
    """(mean, number of values that took part): the count is the metric's denominator."""
    found = [value for value in values if value is not None]
    return (sum(found) / len(found) if found else None), len(found)


def percentile(values: Sequence[float], share: float) -> float | None:
    """Nearest-rank percentile (`share` 0..1)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def live_latencies(scores: Sequence[CaseScore]) -> list[float]:
    """Latencies of live calls only: a cache hit replays a stored reply in milliseconds.

    Retrieval-only scores (`cached` is None) count as live; there is no LLM to cache.
    """
    return [s.latency_s for s in scores if s.latency_s is not None and not s.cached]


def aggregate(scores: Sequence[CaseScore]) -> dict[str, Any]:
    """The metrics of one run, plus `n`: how many cases each rate was computed from.

    Cases that failed with an error are counted but not averaged. Answerability is binary:
    a system "answers" when it produced at least one claim.
    """
    ok = [score for score in scores if score.error is None]
    gen = [score for score in ok if score.predicted is not None]
    values: dict[str, Any] = {"cases": len(scores), "errors": len(scores) - len(ok)}
    counts: dict[str, int] = {}

    def put(key: str, found: Iterable[float | None]) -> None:
        values[key], counts[key] = _average(found)

    put("doc_recall_at_5", (s.doc_recall5 for s in ok))
    put("doc_mrr", (s.doc_rr for s in ok))
    put("doc_recall_at_context", (s.doc_recall_context for s in ok))
    put("section_recall_at_5", (s.recall5 for s in ok))
    put("section_mrr", (s.rr for s in ok))
    put("section_recall_at_context", (s.recall_context for s in ok))
    put("overlap_recall_at_5", (s.overlap5 for s in ok))
    put("doc_citation_precision", (s.doc_cit_precision for s in gen))
    put("doc_citation_recall", (s.doc_cit_recall for s in gen))
    put("section_citation_precision", (s.cit_precision for s in gen))
    put("section_citation_recall", (s.cit_recall for s in gen))
    put("trap_rate", (None if s.trap is None else float(s.trap) for s in gen))
    put("outcome_accuracy", (float(outcome_correct(s.expected, s.predicted or "")) for s in gen))

    answered = [s for s in gen if (s.claims or 0) > 0]
    abstained = [s for s in gen if (s.claims or 0) == 0]
    expect_abstain = [s for s in gen if s.expected in ABSTAIN_LIKE]
    expect_answer = [s for s in gen if s.expected in ANSWERABLE]
    put("abstain_recall", (float((s.claims or 0) == 0) for s in expect_abstain))
    put("abstain_precision", (float(s.expected in ABSTAIN_LIKE) for s in abstained))
    put("answerable_recall", (float((s.claims or 0) > 0) for s in expect_answer))
    put("answerable_precision", (float(s.expected in ANSWERABLE) for s in answered))
    put("false_answer_rate", (float((s.claims or 0) > 0) for s in expect_abstain))
    put("partial_flag_rate", (float(bool(s.flagged)) for s in answered))
    # gate decisions need no LLM, so these also exist in --retrieval-only runs
    decided = [s for s in ok if s.gated is not None]
    put("gated_rate", (float(s.gated) for s in decided))
    put("gate_false_abstain_rate", (float(s.gated) for s in decided if s.expected in ANSWERABLE))
    put("gate_abstain_recall", (float(s.gated) for s in decided if s.expected in ABSTAIN_LIKE))

    # floor decisions need no LLM either; None means the floor was off for that case
    floored = [s for s in ok if s.floor_blocked is not None]
    put("floor_blocked_rate", (float(s.floor_blocked) for s in floored))
    put(
        "floor_false_block_rate",
        (float(s.floor_blocked) for s in floored if s.expected in ANSWERABLE),
    )
    put(
        "floor_abstain_recall",
        (float(s.floor_blocked) for s in floored if s.expected in ABSTAIN_LIKE),
    )
    # A floor-blocked case does not reach the gate, so the gate rows count the other cases only.
    # self-assessed sufficiency: only cases whose prompt asked for a verdict take part
    verdicts = [s for s in gen if s.sufficiency is not None]
    put(
        "sufficiency_no_recall",
        (float(s.sufficiency == "no") for s in verdicts if s.expected in ABSTAIN_LIKE),
    )
    put(
        "sufficiency_false_no_rate",
        (float(s.sufficiency == "no") for s in verdicts if s.expected in ANSWERABLE),
    )
    put("sufficiency_partly_rate", (float(s.sufficiency == "partly") for s in verdicts))
    suppressed = sum(s.suppressed or 0 for s in verdicts)
    values["suppressed_claims_total"] = suppressed if verdicts else None

    claims = sum(s.claims or 0 for s in gen)
    verified = sum(s.verified or 0 for s in gen)
    values["quote_verified_rate"] = verified / claims if claims else None
    # A gated or floor-blocked case never reaches the LLM: it is left out of latency, tokens and
    # cache statistics.
    skipped = [s for s in ok if (s.gated or s.floor_blocked) and s.predicted is not None]
    llm_gen = [s for s in gen if not (s.gated or s.floor_blocked)]
    called = [s for s in ok if s not in skipped]
    latencies = live_latencies(called)
    values["latency_n"] = len(latencies)
    values["answers"] = len(llm_gen)
    values["cached_answers"] = sum(bool(s.cached) for s in llm_gen)
    values["latency_mean"] = mean(latencies)
    values["latency_median"] = median(latencies) if latencies else None
    values["latency_p90"] = percentile(latencies, 0.9)
    values["prompt_tokens_mean"] = mean(s.prompt_tokens for s in llm_gen)
    values["completion_tokens_mean"] = mean(s.completion_tokens for s in llm_gen)
    values["cache_hit_rate"] = mean(float(s.cached) for s in llm_gen if s.cached is not None)
    values["claims_per_answer"] = mean(s.claims for s in gen)
    values["citations_corrected"] = sum(s.corrected or 0 for s in gen) if gen else None
    values["n"] = counts
    return values
