# Corpus

## Layout

| Folder | What goes here | In Git? |
|---|---|---|
| `real/` | Real public documents you download by hand | **No.** Gitignored, never commit |
| `synthetic/` | Synthetic documents you write (fictional "Acme Marketplace", amendments, v2 policies) | Yes |

## File naming

```
<doc_type>__<short-name>__<YYYY-MM-DD>.<pdf|html|md>
```

- `doc_type` is one of `guide`, `policy`, `fee_schedule`, `terms`, `agreement`.
- The date is the version's effective date if known, otherwise the retrieval date.
- Example: `agreement__marketplace-seller-agreement__2026-01-15.pdf`

## Rules

1. Collect documents by hand in a browser; automated fetching only from a site whose terms explicitly allow it (none are assumed to).
2. Check the site's terms of use before you rely on a document.
3. Public documents only. No internal or confidential material and no real seller data, even paraphrased.
4. Add one row per file to [`/SOURCES.md`](../../SOURCES.md) (URL, retrieval date, version, terms checked).
5. Real files stay out of Git. Synthetic files are committed.

## Marketplace Learn guides

Walmart Marketplace Learn guides (marketplacelearn.walmart.com/guides) must be **saved by hand in a
browser** (Save as PDF / Save page as). The site's Terms of Use prohibit tools, agents and scripts
from navigating or searching the site, and limit content to personal, non-commercial use. So: no
scraping or automated fetching, and raw copies stay local, are never committed, and are never
shared. Record each one in `SOURCES.md`.

Suggested workflow:

1. Open each relevant guide in your browser.
2. Use Print > Save as PDF.
3. Name the file per the convention above and put it in `data/corpus/real/`.
4. Add a row to `SOURCES.md`.

Topic areas to look for:

- Account suspension and appeals
- Seller performance standards
- Prohibited and restricted products
- Product content, claims and listing quality
- Fees and commissions
- WFS policies
- Returns, refunds, disputes and claims
- Payments
- Intellectual property
- Trust and safety

## Must-have checklist (from `plan.md` section 7)

5-6 documents is enough for the demo. All links are unverified: confirm each exists and allows reuse.

- [ ] Marketplace Seller Agreement (PDF)
- [ ] Marketplace Terms of Use (PDF)
- [ ] Appeal an account suspension (Seller Help)
- [ ] WFS seller suspension and termination
- [ ] Prohibited products policy pages (pick 2-3: product claims, resold products, home goods)
- [ ] WFS fees

## Nice to have

- [ ] Seller Performance Standards
- [ ] Returns/refund policy for Marketplace sellers
- [ ] Intellectual property / Brand Portal claims policy
- [ ] Referral fee (commission) schedule
- [ ] Prohibited seller activities or trust and safety policy
- [ ] Shipping/delivery requirements

## Synthetic fallback

If you cannot access or reuse a real document, write a synthetic one in `synthetic/` with the same
structure and style (numbered sections, cross-references, deadlines, fee tables). Label it clearly
as synthetic. **Never fabricate updated versions of real documents; use a clearly labelled
synthetic amendment.** Recommended mix: 4-6 real documents plus 2-3 synthetic ones (an amendment
and a v2 policy) for the versioning demo.
