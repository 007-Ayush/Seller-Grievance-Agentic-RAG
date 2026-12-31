"""Evaluation metrics on tiny synthetic places (no index, no LLM)."""

import pytest

from eval.golden import Locator
from eval.metrics import (
    CaseScore,
    Place,
    aggregate,
    citation_precision,
    citation_recall,
    doc_level,
    first_match_rank,
    matches,
    outcome_correct,
    overlap_hit,
    predict_outcome,
    recall,
    reciprocal_rank,
    token_overlap,
    trap_hit,
)
from eval.report import cache_notes, format_table

STEP1 = Place(
    "appeal-account-suspension", "Appeal an account suspension", ("Guide", "Step 1 - Review")
)
FIXED = Place("appeal-account-suspension", "Appeal an account suspension", ())  # no sections
DISPUTE = Place("appeal-dispute-decision", "Appeal a dispute decision", ("What is the policy?",))
FEES = Place("referral-fees", "Referral fees", ("Overview",))
ACCOUNT = Locator("appeal-account-suspension")


def test_locators_match_on_doc_and_section_and_recall_and_mrr_follow() -> None:
    assert matches(Locator("APPEAL-ACCOUNT", "step 1"), STEP1)  # case-insensitive substrings
    assert matches(Locator("referral fees"), FEES)  # the title matches too
    assert not matches(Locator("appeal-account-suspension", "Step 2"), STEP1)
    assert not matches(Locator("appeal-account-suspension"), DISPUTE)

    wanted = [Locator("appeal-account-suspension", "Step 1"), Locator("referral-fees")]
    ranked = [DISPUTE, FEES, STEP1]
    assert recall(wanted, ranked, 1) == 0.0
    assert recall(wanted, ranked, 2) == 0.5
    assert recall(wanted, ranked) == 1.0
    assert first_match_rank(wanted, ranked) == 2 and reciprocal_rank(wanted, ranked) == 0.5
    assert reciprocal_rank(wanted, [DISPUTE]) == 0.0
    assert recall([], ranked) is None and reciprocal_rank([], ranked) is None


def test_fixed_chunks_match_at_document_level_but_never_at_section_level() -> None:
    wanted = [
        Locator("appeal-account-suspension", "Step 1"),
        Locator("appeal-account-suspension", "Step 2"),
        Locator("referral-fees"),
    ]
    assert recall(wanted, [FIXED]) == 0.0  # section names cannot match a chunk without sections
    docs = doc_level(wanted)
    assert docs == [Locator("appeal-account-suspension"), Locator("referral-fees")]  # distinct
    assert recall(docs, [FIXED]) == 0.5  # the right document is found
    assert reciprocal_rank(docs, [DISPUTE, FIXED]) == 0.5
    assert citation_precision(docs, [FIXED, DISPUTE]) == 0.5  # one cited chunk of two is on target
    assert citation_recall(docs, [FIXED]) == 0.5
    assert citation_precision(docs, []) is None  # nothing cited: precision is undefined
    assert citation_recall(docs, []) == 0.0
    trap = [Locator("appeal-dispute-decision")]
    assert trap_hit(trap, [FIXED, DISPUTE]) is True
    assert trap_hit(trap, [FIXED]) is False
    assert trap_hit([], [FIXED]) is None  # no trap defined for this case


def test_token_overlap_finds_a_chunk_that_shares_enough_of_the_source() -> None:
    source = "Send one appeal with supporting evidence within the window"
    near = "You may send one appeal, with supporting evidence, later"  # 6 of 9 source words
    far = "Referral fees depend on the category"  # only 'the'
    assert token_overlap(source, near) == pytest.approx(6 / 9)
    assert token_overlap(source, far) == pytest.approx(1 / 9)
    assert overlap_hit(source, [far, near]) == 1.0
    assert overlap_hit(source, [far]) == 0.0
    assert overlap_hit(source, [near], threshold=0.8) == 0.0
    assert overlap_hit(None, [near]) is None and overlap_hit("", [near]) is None
    assert token_overlap("", near) == 0.0


def test_answerability_metrics_come_with_their_counts() -> None:
    assert [predict_outcome(0, 0), predict_outcome(2, 0), predict_outcome(2, 1)] == [
        "abstain", "answer", "partial",
    ]  # fmt: skip
    assert outcome_correct("human", "abstain") and not outcome_correct("partial", "answer")

    scores = [
        CaseScore("a", "abstain", predicted="abstain", claims=0, verified=0),
        CaseScore("b", "human", predicted="partial", claims=2, verified=1, flagged=True),
        CaseScore(
            "c", "answer", predicted="answer", claims=3, verified=3, flagged=False, trap=True
        ),
        CaseScore("d", "partial", predicted="partial", claims=2, verified=2, flagged=True),
        CaseScore("e", "answer", predicted="abstain", claims=0, verified=0),
        CaseScore("f", "answer", error="model unreachable"),  # counted, never averaged
    ]
    found = aggregate(scores)
    counts = found["n"]
    assert (found["cases"], found["errors"]) == (6, 1)
    # expected abstain/human: a, b. Only a gave no claim.
    assert (found["abstain_recall"], counts["abstain_recall"]) == (0.5, 2)
    assert (found["false_answer_rate"], counts["false_answer_rate"]) == (0.5, 2)
    # no claims: a, e. Only a was expected to abstain.
    assert (found["abstain_precision"], counts["abstain_precision"]) == (0.5, 2)
    # expected answer/partial: c, d, e. c and d gave claims.
    assert found["answerable_recall"] == pytest.approx(2 / 3) and counts["answerable_recall"] == 3
    # claims given: b, c, d. c and d were expected answerable.
    assert found["answerable_precision"] == pytest.approx(2 / 3)
    assert counts["answerable_precision"] == 3
    assert found["partial_flag_rate"] == pytest.approx(2 / 3)  # b and d list gaps; c does not
    assert found["outcome_accuracy"] == pytest.approx(3 / 5)  # secondary 3-class score
    assert found["quote_verified_rate"] == pytest.approx(6 / 7)
    assert (found["trap_rate"], counts["trap_rate"]) == (1.0, 1)  # one trap case, and it fell in
    assert found["doc_recall_at_5"] is None  # no expected sections in these scores


def test_latency_statistics_ignore_cached_answers() -> None:
    def answer(case_id: str, latency: float, *, cached: bool) -> CaseScore:
        return CaseScore(
            case_id,
            "answer",
            predicted="answer",
            claims=1,
            verified=1,
            latency_s=latency,
            cached=cached,
        )

    mixed = aggregate(
        [
            answer("a", 0.05, cached=True),
            answer("b", 10.0, cached=False),
            answer("c", 20.0, cached=False),
        ]
    )
    assert (mixed["latency_mean"], mixed["latency_median"]) == (15.0, 15.0)
    assert (mixed["latency_n"], mixed["cached_answers"], mixed["answers"]) == (2, 1, 3)
    assert mixed["cache_hit_rate"] == pytest.approx(1 / 3)

    replayed = aggregate([answer("a", 0.05, cached=True)])
    assert replayed["latency_mean"] is None and replayed["latency_p90"] is None
    assert replayed["latency_n"] == 0 and replayed["cache_hit_rate"] == 1.0
    assert "n/a (all cached)" in format_table({"hybrid": replayed})
    notes = cache_notes({"hybrid": replayed})
    assert "LLM cache: 1 of 1 answers served from cache." in notes
    assert any("latency numbers are computed only over live" in note for note in notes)

    retrieval_only = aggregate([CaseScore("r", "answer", latency_s=0.2)])  # no LLM: always live
    assert retrieval_only["latency_n"] == 1 and retrieval_only["latency_mean"] == 0.2
    assert cache_notes({"basic": retrieval_only}) == ["LLM cache: no LLM answers in this run."]


def test_sufficiency_metrics_use_only_cases_that_have_a_verdict() -> None:
    def scored(case_id: str, expected: str, verdict: str | None, dropped: int = 0) -> CaseScore:
        return CaseScore(
            case_id, expected, predicted="answer", claims=1, sufficiency=verdict, suppressed=dropped
        )

    found = aggregate(
        [
            scored("a", "abstain", "no", dropped=2),
            scored("b", "abstain", "partly"),
            scored("c", "answer", "no"),
            scored("d", "partial", "partly"),
            scored("e", "answer", "yes"),
            scored("f", "answer", None),  # a prompt without a verdict, or a floor block: ignored
        ]
    )
    assert found["sufficiency_no_recall"] == 0.5 and found["n"]["sufficiency_no_recall"] == 2
    assert found["sufficiency_false_no_rate"] == pytest.approx(1 / 3)
    assert found["sufficiency_partly_rate"] == pytest.approx(2 / 5)
    assert found["suppressed_claims_total"] == 2
    assert "Claims dropped after a 'no'" in format_table({"hybrid": found})

    plain = aggregate([CaseScore("a", "answer", predicted="answer", claims=1)])
    assert plain["sufficiency_partly_rate"] is None and plain["suppressed_claims_total"] is None
