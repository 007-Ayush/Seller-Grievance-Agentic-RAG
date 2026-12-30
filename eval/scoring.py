"""Turn one case's hits and answer into a `CaseScore` (the glue between pipeline types and metrics).

Retrieval metrics use the RANKED hits only (steps added by sibling expansion are left out) for
Recall@5 and MRR, and everything the LLM saw for Recall@context. Section-level metrics are only
computed when the chunks have sections (`sectioned=True`); fixed chunks have none, so those fields
stay None (reported as n/a) instead of a misleading 0.
"""

from eval.golden import Case
from eval.metrics import (
    CaseScore,
    Place,
    citation_precision,
    citation_recall,
    doc_level,
    first_match_rank,
    overlap_hit,
    predict_outcome,
    recall,
    reciprocal_rank,
    trap_hit,
)
from rag.chunking.models import Chunk
from rag.generation.answer import Answer
from rag.retrieval.hit import Hit

RECALL_K = 5  # Recall@k and MRR look at the first 5 ranked hits in both modes


def place_of(chunk: Chunk) -> Place:
    return Place(chunk.doc_id, chunk.doc_title, tuple(chunk.section_path))


def score_retrieval(case: Case, hits: list[Hit], *, sectioned: bool = True) -> CaseScore:
    """Retrieval metrics of one case at document level, section level and text overlap."""
    ranked_hits = [hit for hit in hits if not hit.expanded][:RECALL_K]
    ranked = [place_of(hit.chunk) for hit in ranked_hits]
    context = [place_of(hit.chunk) for hit in hits]
    docs = doc_level(case.expected_sections)
    score = CaseScore(
        case.id,
        case.expected_outcome,
        doc_rank=first_match_rank(docs, ranked),
        doc_recall5=recall(docs, ranked, RECALL_K),
        doc_recall_context=recall(docs, context),
        doc_rr=reciprocal_rank(docs, ranked),
        overlap5=overlap_hit(case.source_text, [hit.chunk.text for hit in ranked_hits]),
    )
    if sectioned:
        locators = case.expected_sections
        score.first_rank = first_match_rank(locators, ranked)
        score.recall5 = recall(locators, ranked, RECALL_K)
        score.recall_context = recall(locators, context)
        score.rr = reciprocal_rank(locators, ranked)
    return score


def _flags(answer: Answer, verified: int) -> str:
    counts = {
        "unsupported": sum(claim.unsupported for claim in answer.claims),
        "unverified": answer.claims_total - verified,
        "step_mismatch": sum(claim.step_mismatch for claim in answer.claims),
    }
    return " ".join(f"{name}={count}" for name, count in counts.items() if count)


def add_generation(
    score: CaseScore, case: Case, hits: list[Hit], answer: Answer, *, sectioned: bool = True
) -> None:
    """Fill in the answer metrics: answerability, citations, traps, quote checks and cost."""
    chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
    cited_ids = dict.fromkeys(c.chunk_id for claim in answer.claims for c in claim.citations)
    cited = [place_of(chunks[chunk_id]) for chunk_id in cited_ids if chunk_id in chunks]
    docs = doc_level(case.expected_sections)
    score.predicted = predict_outcome(answer.claims_total, len(answer.not_covered))
    score.claims = answer.claims_total
    score.verified = sum(claim.quote_verified for claim in answer.claims)
    score.flagged = bool(answer.not_covered or answer.missing_info)
    score.doc_cit_precision = citation_precision(docs, cited)
    score.doc_cit_recall = citation_recall(docs, cited)
    if sectioned:
        score.cit_precision = citation_precision(case.expected_sections, cited)
        score.cit_recall = citation_recall(case.expected_sections, cited)
    # A trap locator may name a section; fixed chunks have none, so they are checked by document.
    traps = case.must_not_cite if sectioned else doc_level(case.must_not_cite)
    score.trap = trap_hit(traps, cited)
    score.prompt_tokens = answer.prompt_tokens
    score.completion_tokens = answer.completion_tokens
    score.cached = answer.cached
    score.corrected = answer.citations_corrected
    score.sufficiency = answer.sufficiency
    score.suppressed = answer.suppressed_claims
    score.flags = _flags(answer, score.verified)
