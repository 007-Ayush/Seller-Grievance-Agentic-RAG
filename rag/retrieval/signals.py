"""Confidence signals from the raw candidate lists of one hybrid search (the input of `rag.gate`).

Fused RRF scores are rank-based: the best hit always looks "good", whatever the question. These
signals use what the retrievers measured instead. All four are plain numbers in 0..1.5.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from rag.retrieval.hit import Hit
from rag.retrieval.index import Index, tokenize

TOP_RANKED = 5  # idf_coverage looks at the best 5 ranked hits
BM25_NORM_CAP = 1.5
# Generic words that say nothing about the topic of a seller's question. `tokenize` already drops
# articles and prepositions; these are the pronouns, auxiliaries and question words it keeps.
GENERIC_WORDS = frozenset(
    "i me my we our you your it its he she they them their do does did can could should would "
    "will shall may might must what how when why which who whom whose where there here am been "
    "being have has had not no yes if so but from about any some into out up off over under than "
    "then these those just also very get got need want please like know tell ask able".split()
)


@dataclass(frozen=True)
class RetrievalSignals:
    """What the retrievers measured for one question (see `compute_signals`)."""

    dense_top1: float  # best raw cosine similarity among the dense candidates
    dense_top3_mean: float  # mean of the three best (fewer if fewer candidates)
    bm25_top1_norm: float  # best BM25 score / sum of the idf of the query terms, clipped 0..1.5
    idf_coverage: float  # idf-weighted share of the question's content terms found in the top 5
    # Cross-encoder logits of the best candidates (raw scale, not 0..1); None when rerank is off
    rerank_top1: float | None = None
    rerank_top3_mean: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            name: None if value is None else round(value, 4)
            for name, value in asdict(self).items()
        }


def content_terms(question: str) -> list[str]:
    """The distinct topic words of the ORIGINAL question (no synonym additions), in order."""
    return list(dict.fromkeys(t for t in tokenize(question) if t not in GENERIC_WORDS))


def _idf(index: Index, term: str, unknown: float) -> float:
    """BM25 idf of `term`; a term the corpus never contains counts as the maximum idf."""
    return float(index.bm25.idf.get(term, unknown))


def _max_idf(index: Index) -> float:
    return max(index.bm25.idf.values(), default=0.0)


def idf_coverage(index: Index, question: str, hits: Sequence[Hit]) -> float:
    """Share (by idf weight) of the question's content terms found in the text, section path or
    document title of the first `TOP_RANKED` hits. Unknown terms weigh the most and are never
    found, so a question about something the corpus does not mention scores low.
    """
    terms = content_terms(question)
    if not terms:
        return 1.0  # nothing to judge: do not penalise
    seen: set[str] = set()
    for hit in hits[:TOP_RANKED]:
        chunk = hit.chunk
        seen.update(tokenize(" ".join([chunk.text, *chunk.section_path, chunk.doc_title])))
    unknown = _max_idf(index)
    total = sum(_idf(index, term, unknown) for term in terms)
    found = sum(_idf(index, term, unknown) for term in terms if term in seen)
    return found / total if total else 1.0


def bm25_top1_norm(index: Index, search_query: str, sparse: Sequence[Hit]) -> float:
    """Best BM25 score divided by the sum of the idf of the query terms, clipped to 0..1.5.

    A BM25 score has no natural scale (it grows with query length), and the score of the query
    against itself is not available. A term's contribution is at most idf * (k1 + 1), so dividing
    by the summed idf makes the number comparable across questions. A query term the corpus does
    not contain counts with the maximum idf in the divisor (it can never add to the score), so
    questions full of unknown words score low.
    """
    terms = tokenize(search_query)
    if not terms or not sparse:
        return 0.0
    unknown = _max_idf(index)
    total = sum(_idf(index, term, unknown) for term in terms)
    return min(max(sparse[0].score / total, 0.0), BM25_NORM_CAP) if total else 0.0


def compute_signals(
    index: Index,
    *,
    question: str,
    search_query: str,
    dense: Sequence[Hit],
    sparse: Sequence[Hit],
    ranked: Sequence[Hit],
    rerank_scores: Sequence[float] | None = None,
) -> RetrievalSignals:
    """The signals. `dense` and `sparse` are the raw candidate lists, best first; `ranked`
    is the final ranked hits; `question` is the seller's own wording and `search_query` the text
    that was searched (question plus any synonym terms). `rerank_scores` are the cross-encoder
    scores of the candidates, best first (None: no reranker).
    """
    top3 = [hit.score for hit in dense[:3]]
    rerank_top3 = list(rerank_scores[:3]) if rerank_scores else []
    return RetrievalSignals(
        dense_top1=dense[0].score if dense else 0.0,
        dense_top3_mean=sum(top3) / len(top3) if top3 else 0.0,
        bm25_top1_norm=bm25_top1_norm(index, search_query, sparse),
        idf_coverage=idf_coverage(index, question, ranked),
        rerank_top1=rerank_top3[0] if rerank_top3 else None,
        rerank_top3_mean=sum(rerank_top3) / len(rerank_top3) if rerank_top3 else None,
    )
