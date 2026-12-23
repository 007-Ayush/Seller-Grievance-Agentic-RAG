# Synthetic corpus

> **These documents are entirely fictional.** They describe a made-up marketplace ("Acme Marketplace"), were written from scratch, and contain no licensed or real-company text. They **may be committed** to the repository and shared freely. Nothing here is a real agreement or policy.

Each file carries `synthetic: true` and a `disclaimer` in its YAML front matter, plus a `> SYNTHETIC DOCUMENT...` banner as the first line of the body. Real, licensed material lives in `../real/` and must not be committed.

## Documents

| File | Purpose |
|---|---|
| `agreement__acme-seller-agreement__2026-01-15.md` | A contract-style Seller Agreement (20 numbered Sections, `(a)`/`(i)` sub-clauses, about 5,000 words). Exercises clause-aware chunking, cross-reference resolution, defined terms, conflicting clauses, wrong-process traps and "not covered" answers. |

## Planted test features (Acme Seller Agreement)

All section references are to `agreement__acme-seller-agreement__2026-01-15.md`.

| # | Feature | Where | What it tests |
|---|---|---|---|
| a | **Notice conflict** | 12(a) vs 16(c) | 12(a) lets Acme terminate "immediately and without notice" for cause. 16(c) says Acme gives notice of *any* account action (termination included) via Seller Center and email. The agent should surface the tension, not pick silently. |
| b | **Appeals and the wrong-process trap** | 13(a), 13(c), 13(d) (also 8(f), 10(e)) | 13(a): suppression/suspension appeals within **20 days** via the Seller Center "Case" form, decision within **15 Business Days**. 13(c): termination is **final, not appealable**. 13(d): order/return/refund disputes (Qualified Disputes) go through **Section 8**, not Section 13. A model that applies the 20-day appeal rule to a return dispute, or promises an appeal against termination, is wrong. |
| c | **Resolvable cross-references** | 11(d) -> 6(c); 12(e) -> 11(b) | 11(d) points to 6(c) (Payment Freeze) for the effect of suspension on payouts. 12(e) points to "the Cure Period in Section 11(b)". Other references (5(d)->12(c), 4(d)->11(a)(ii), 7(e)->17(b), 9(c)->10/11) also resolve. Tests multi-hop retrieval. |
| d | **Defined term used elsewhere** | Defined in 1(n); used in 8(b)-(e), 11(c), 13(d) | "Qualified Dispute" requires filing in Seller Center within **45 days** of Delivery, with order number and reason/evidence. Retrieval of Section 8 or 13 alone is not enough to answer what it means. |
| e | **Precedence** | 17(a), 17(b) (also 7(e)) | 17(a): this Agreement controls over Acme Policies. 17(b): a Program Addendum (e.g. "Acme Fulfilment Program Terms") controls over this Agreement **only for that program** and only for matters it addresses. |
| f | **Deliberate gap** | (no clause) | Nothing in the document covers collection or handling of sales tax. The word never appears. The correct answer is "not covered in the corpus". Any confident answer is a hallucination. |
| g | **Payout conflict** | 6(d) vs 11(c) (also 6(c), 11(d)) | 6(d): during a suspension, every payout is held until the investigation ends. 11(c): funds not in dispute are released within **10 days** of suspension. The two are never reconciled in the text. |
| h | **Naming drift** | see list below | The same agreement and the same policies appear under different names. Tests query normalisation and alias matching. |
| i | **Cure Period** | 11(b) (also 12(e), 1(f)) | **7 days** from the suspension notice, only for a *first-time* performance failure, and only for suspensions on that ground. 12(e) bars termination on that ground alone until the Cure Period ends unremedied. |

### Naming drift detail (feature h)

- The agreement: "this Agreement" (Sections 1, 5, 12, 13, 17 and others); "the Seller Agreement" (Sections 2, 6, 12, 15); "the Marketplace Agreement" (Sections 4, 7, 10, 19, 20).
- The policies: "Acme Policies" (Sections 1, 4, 8, 16, 17); "Seller Policies" (Sections 3, 7, 9). The text never says these are the same thing.

## Other facts for golden-set questions

| Topic | Fact | Section |
|---|---|---|
| Hold | Up to **14 days** | 6(a) |
| Reserve | Up to **90 days**, capped at **25%** of trailing 30-day Gross Sales | 6(b) |
| Payment Freeze | Lasts while an investigation is open, reviewed at least every **30 days** | 6(c) |
| Fee changes | **30 days'** notice | 5(d), 16(a), 16(b) |
| Fee statement objection | **60 days** | 5(e) |
| Refund administration fee | 20% of the referral fee or $5.00, whichever is lower | 5(c) |
| Dispute filing window | **45 days** after Delivery | 1(n), 8(c) |
| Dispute decision time | **10 Business Days** after the response period | 8(e) |
| Performance thresholds | **Not in this document**: they live in "Acme Performance Standards" (not in the corpus) | 9(a) |
| Referral fee rates | **Not in this document**: they live in "Acme Referral Fee Schedule" (not in the corpus) | 5(b) |
| Termination for convenience | **30 days'** notice | 12(b) |
| Infringement counter-notice | **10 Business Days** | 14(c) |
| Repeat violations | 3 prohibited-product removals or 3 valid infringement reports in 12 months | 4(d), 14(d) |

Referenced but intentionally absent documents (the agent should say "not in the corpus"): Acme Prohibited Products Policy, Acme Referral Fee Schedule, Acme Returns Policy, Acme Performance Standards, Acme Fulfilment Program Terms.
