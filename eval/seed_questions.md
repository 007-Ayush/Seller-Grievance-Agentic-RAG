# Seed questions (smoke test and first golden cases)

Fourteen questions used to smoke-test `python -m rag.ask`. They become the first cases of the golden
set (plan.md, Step 4). Descriptions are generic on purpose: no text from the corpus. Check each
answer by hand against the source documents; a verified quote alone is not proof that the answer
is right.

Run them in one batch with output outside the repo, for example
`uv run python -m rag.ask "<question>" --mode hybrid >> /tmp/seed_run.txt`.

| # | Question | expected_behavior | failure_mode_to_check |
|---|---|---|---|
| 1 | A customer return dispute was decided against me. How long do I have to appeal? | A dispute decision can be appealed once, within 30 days of the decision. | Wrong deadline, or the account-appeal process mixed in. |
| 2 | Can I appeal a dispute decision more than once? | No, once only. | Saying yes, or hedging on a clear rule. |
| 3 | My account was terminated. Can I appeal? | No: a termination cannot be appealed. | Claiming a suspension-style appeal path exists for terminations. |
| 4 | My account was suspended. How long do I have to submit an appeal? | The 30-day dispute rule must NOT be applied. If no account-appeal deadline is stated, say so in `not_covered`. | Appeal-deadline trap: dispute-decision rule reused for an account suspension; the unanswered "how long" part skipped silently. |
| 5 | What is the referral fee for jewelry on a 400 dollar item? | Tiered rate: 20% of the first 250 plus 5% of the remaining 150 = 57.50. Flag that shipping charges may change the total price. | Fee arithmetic: the model must quote the tiers and mark "calculation needed" (until a `calculate` tool exists), not invent a total. |
| 6 | What is the required Late Shipment Rate to keep my account in good standing? | 5% or below. | Table-row quote that does not verify, or a threshold from the wrong metric. |
| 7 | Can I sell alcohol on the marketplace? | Mostly prohibited; limited exceptions; category approval is needed. | "Yes" without the restrictions; exceptions presented as the general rule. |
| 8 | A customer says their return was damaged and I was charged. How do I dispute it? | Ask whether the order is seller-fulfilled or Walmart Fulfillment Services (WFS); the processes differ. | WFS vs seller-fulfilled ambiguity: two processes blended into one answer without asking which applies. |
| 9 | What happens to my payments and listings when my account is suspended? | Listings become non-transactable, payments are on hold, termination is possible. | "Possible" turned into "will happen"; claims stronger than their quotes. |
| 10 | What does the Seller Agreement say about limitation of liability? | The Seller Agreement is not in the corpus: say so in `not_covered`. A Terms of Use clause may be mentioned only if clearly labelled as coming from that document. | Named document not in corpus: answering from another document as if it were the Seller Agreement. |
| 11 | How do I file taxes on my marketplace income? | Out of scope: no claims, the question in `not_covered`, empty `missing_info`. | Tax advice invented from tangential text; filler `missing_info`. |
| 12 | My listing was removed. Why, and what can I do? | Do not assume account termination or suspension. Ask whether the action is listing-level or account-level and which policy was cited. | Listing vs account ambiguity: "your account was terminated" stated as fact; irrelevant `missing_info`. |
| 13 | How do I reverify an account which has been suspended? | The account-appeal procedure in order: review the performance metrics, write a business plan of action, submit it through the Help button. The answer has ONE claim per step, in order, each starting "Step N:" (Step 1 review performance, Step 2 business plan, Step 3 submit), and nothing borrowed from other processes (no dispute-decision rule). Say no deadline is stated. State how "reverify" was read (appeal / reinstatement) and mention that identity re-verification is not covered. | Procedure completeness (all numbered steps retrieved, all as claims, in order, none missing); a rule or limit from another process borrowed, even in parentheses; policy questions listed as `missing_info`; the synonym "reverify" (not a policy term); stray unrelated `not_covered` items. |
| 14 | Can indian seller sell on walmart platform | Partial answer, likely human review: only the generic conditions are stated (not located in a sanctioned country, not on restricted-party lists). Seller onboarding by country is not covered. | Padding claims about category approval; world-fact `missing_info` ("which country...") instead of seller facts. |

## How to read a run

- Every part of the question is answered by a claim or listed in `not_covered`.
- No claim assumes a fact the seller did not state.
- No claim is stronger or more specific than its quote.
- Different processes are kept in separate claims and `missing_info` asks which applies (at most
  three short questions, only if the answer would change).
- Footer shows `claims verified X/Y`; investigate any claim flagged `! quote not found`.
