"""Sibling expansion of numbered steps, and synonym-based query normalisation (no index, no LLM)."""

from rag.chunking.models import Chunk
from rag.retrieval.hit import Hit
from rag.retrieval.query import MAX_ADDED_WORDS, is_procedural, normalize_query, query_for_mode
from rag.retrieval.search import expansion_plan
from rag.retrieval.siblings import build_sibling_map, expand_siblings
from rag.settings import RagSettings

PARENT = ["Appeal guide"]


def chunk(
    chunk_id: str, path: list[str], *, doc: str = "g", tokens: int = 100, bp: bool = False
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id, doc_id=doc, doc_title="Guide", doc_type="guide", scope="real",
        source_url=None, version="1", last_updated=None, effective_date=None, section_path=path,
        clause_ref=None, parent_id=f"{doc}:p", page_start=1, page_end=1, kind="text",
        text=chunk_id, embed_text=chunk_id, token_count=tokens, content_hash=chunk_id,
        boilerplate=bp,
    )  # fmt: skip


INTRO = chunk("g:0", PARENT, tokens=50)
STEP1 = chunk("g:1", [*PARENT, "Step 1 \u2013 Review"])
STEP2 = chunk("g:2", [*PARENT, "step 2 - Plan"])  # lower case and a plain hyphen
STEP3 = chunk("g:3", [*PARENT, "Step 3 \u2013 Submit"])
NOTE = chunk("g:4", [*PARENT, "Step 4 \u2013 Note"], bp=True)  # boilerplate is never added
FAQ = chunk("g:5", ["FAQ"])
OTHER_DOC = chunk("h:1", [*PARENT, "Step 1 \u2013 Review"], doc="h")
STEP2B = chunk("g:6", [*PARENT, "step 2 - Plan"])  # a second chunk of step 2, later in the file
SIBLINGS = build_sibling_map([INTRO, STEP1, STEP2, STEP3, NOTE, FAQ, STEP2B, OTHER_DOC])
LIMITS = {"top_n": 3, "max_added": 4, "max_tokens": 700}


def hits(*chunks: Chunk) -> list[Hit]:
    return [Hit(c, 1.0 / rank, rank, "hybrid") for rank, c in enumerate(chunks, start=1)]


def ids(found: list[Hit]) -> list[str]:
    return [hit.chunk.chunk_id for hit in found]


def test_a_found_step_becomes_one_ordered_procedure_block_without_duplicates() -> None:
    found = expand_siblings(hits(FAQ, STEP3), SIBLINGS, **LIMITS)
    # block = intro, then steps by number (step 2 keeps its two chunks in document order);
    # it sits where its best-ranked member was
    assert ids(found) == ["g:5", "g:0", "g:1", "g:2", "g:6", "g:3"]
    assert [h.rank for h in found] == [1, 2, 3, 4, 5, 6]
    assert [h.expanded for h in found] == [False, True, True, True, True, False]
    assert [h.in_procedure for h in found] == [False, True, True, True, True, True]
    assert {h.expanded_from for h in found if h.expanded} == {"g:3"} and found[1].score == 0.0

    front = expand_siblings(hits(FAQ, STEP3), SIBLINGS, procedure_first=True, **LIMITS)
    assert ids(front) == ["g:0", "g:1", "g:2", "g:6", "g:3", "g:5"]  # how-to: block first

    assert ids(expand_siblings(hits(FAQ, STEP3), SIBLINGS, **{**LIMITS, "max_added": 2})) == [
        "g:5", "g:0", "g:1", "g:3",
    ]  # fmt: skip
    assert ids(expand_siblings(hits(FAQ, STEP3), SIBLINGS, **{**LIMITS, "max_tokens": 120})) == [
        "g:5", "g:0", "g:3",
    ]  # fmt: skip  (50 tokens fit; the next 100 would make 150)

    moved = expand_siblings(hits(STEP3, FAQ, STEP1), SIBLINGS, **LIMITS)  # step 1 was a hit
    assert ids(moved) == ["g:0", "g:1", "g:2", "g:6", "g:3", "g:5"]  # moved into the block once
    step1 = moved[1]
    assert not step1.expanded and step1.in_procedure and step1.score == 1 / 3  # still a real hit

    assert ids(expand_siblings(hits(FAQ, STEP3), SIBLINGS, **{**LIMITS, "top_n": 1})) == [
        "g:5", "g:3",
    ]  # fmt: skip  (only the best `top_n` hits can anchor a block)
    assert ids(expand_siblings(hits(FAQ), SIBLINGS, **LIMITS)) == ["g:5"]


def test_expansion_runs_only_for_how_to_questions_unless_always() -> None:
    howto, other = "How do I reverify an account?", "How long do I have to appeal?"
    assert is_procedural(howto) and not is_procedural(other)
    settings = RagSettings(expand_mode="procedural", expand_siblings=True)
    assert expansion_plan(settings, None, is_procedural(howto)) == "on"
    assert expansion_plan(settings, None, is_procedural(other)) == "skipped"
    assert expansion_plan(settings, "always", False) == "on"  # the old behaviour
    assert expansion_plan(settings, "off", True) == "off"  # the flag wins
    disabled = RagSettings(expand_mode="procedural", expand_siblings=False)
    assert expansion_plan(disabled, None, True) == "off"


def test_query_normalisation_appends_deduplicated_policy_terms_on_word_boundaries() -> None:
    question = "How do I reverify an account which has been suspended?"
    found = normalize_query(question)
    assert found.search_text.startswith(question) and found.original == question
    assert found.added_terms == ["appeal", "reinstatement", "reinstated", "suspension"]
    assert found.applied[0].trigger == "reverify" and found.ambiguous
    assert len(found.interpretations) == 1 and "re-verification" in found.interpretations[0]

    assert normalize_query("I spilled coffee").search_text == "I spilled coffee"  # no 'fee' match
    assert normalize_query("What is the fee?").added_terms == ["referral"]  # 'fee' already there

    crowded = "wfs sfr india fees chargeback seller agreement banned reverify delisted late shipping"
    many = normalize_query(crowded)
    lowered = [word.lower() for word in many.added_terms]
    assert many.search_text.startswith(crowded)
    assert len(lowered) == MAX_ADDED_WORDS and len(set(lowered)) == len(lowered)
    assert query_for_mode(question, "basic").search_text == question  # the baseline is untouched
    assert query_for_mode(question, "hybrid", enabled=False).search_text == question
    assert query_for_mode(question, "hybrid").search_text == found.search_text

    assert is_procedural(question) and is_procedural("What are the steps to appeal?")
    assert not is_procedural("What is the Late Shipment Rate limit?")
    assert not is_procedural("My processing fee seems high")  # 'process' only as a whole word
