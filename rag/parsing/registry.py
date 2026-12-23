"""Filename -> canonical document metadata.

Corpus filenames are whatever the browser saved ("Seller Privilages.pdf", a curly apostrophe in
"Children's"), so matching is done on a normalised key: lower case, apostrophes removed,
every other run of non-alphanumerics collapsed to one space. Aliases cover known typos.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rag.parsing.models import DOC_TYPES

DATE_PLACEHOLDER = "{date}"


@dataclass(frozen=True)
class RegistryEntry:
    canonical_name: str  # may contain "{date}": filled from the PDF's own "Last updated" date
    doc_type: str
    aliases: tuple[str, ...]
    date_confirmed: bool = True
    title: str | None = None  # for PDFs that carry no machine-readable title
    requires_last_updated: bool = True  # False: no 'Last updated' line (the Terms of Use)

    @property
    def short_name(self) -> str:
        return self.canonical_name.split("__")[1]

    @property
    def date_from_pdf(self) -> bool:
        return DATE_PLACEHOLDER in self.canonical_name

    def doc_id(self, last_updated: str | None) -> str:
        return self.canonical_name.replace(DATE_PLACEHOLDER, last_updated or "undated")


def normalise_name(name: str) -> str:
    stem = re.sub(r"\.pdf$", "", Path(name).name, flags=re.I)
    text = unicodedata.normalize("NFKC", stem).lower()
    text = re.sub(r"[’'`]", "", text)
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


_J = "jewelry watches precious gemstones currency coins and precious metals covered goods"

ENTRIES: tuple[RegistryEntry, ...] = (
    RegistryEntry(
        "guide__appeal-dispute-decision__2026-03-05", "guide", ("appeal a dispute decision",)
    ),
    RegistryEntry(
        "guide__dispute-customer-return__2025-09-10",
        "guide",
        ("dispute a customer return in seller center",),
    ),
    RegistryEntry(
        "guide__wfs-returns-reimbursement-disputes__2026-04-02",
        "guide",
        ("wfs customerreturnsreimbursement and dispute processes",),
    ),
    RegistryEntry(
        "guide__selling-privileges__2026-12-16",
        "guide",
        ("seller privilages", "seller privileges"),
    ),
    RegistryEntry(
        "guide__appeal-account-suspension-suppression__{date}",
        "guide",
        ("appeal an account suspension or suppression",),
    ),
    RegistryEntry(
        "policy__prohibited-products-overview__2026-06-05",
        "policy",
        ("prohibited products policy overview",),
    ),
    RegistryEntry(
        "policy__prohibited-childrens-products__2025-12-11",
        "policy",
        ("prohibited product policy childrens products",),
    ),
    RegistryEntry(
        "policy__prohibited-alcohol__2025-12-10", "policy", ("prohibited products policy alcohol",)
    ),
    RegistryEntry(
        "policy__prohibited-cosmetics__2026-07-09",
        "policy",
        ("prohibited products policy cosmetic products",),
    ),
    RegistryEntry(
        "policy__prohibited-firearms__2025-12-11",
        "policy",
        ("prohibited products policy firearms",),
    ),
    RegistryEntry(
        "policy__prohibited-jewelry-covered-goods__2025-12-11",
        "policy",
        (f"prohibited products policy {_J}",),
    ),
    RegistryEntry(
        "policy__prohibited-hazardous-items__2025-12-11",
        "policy",
        ("prohibited products policy hazardous items",),
    ),
    RegistryEntry(
        "policy__suppression-pause-suspension-termination__2026-10-02",
        "policy",
        ("suppression pause suspension and termination policy",),
    ),
    RegistryEntry(
        "policy__seller-performance-standards__2026-12-21",
        "policy",
        ("seller performance standards",),
    ),
    RegistryEntry(
        "policy__seller-fulfilled-returns__2026-08-31",
        "policy",
        ("seller fulfilled returns policy",),
    ),
    RegistryEntry(
        "fee_schedule__referral-fees-contract-categories__2026-12-21",
        "fee_schedule",
        ("referral fee schedule for contract categories",),
    ),
    RegistryEntry(
        "terms__marketplace-terms-of-use__2024-06-03",
        "terms",
        ("walmartmarketplace termsofuse",),
        date_confirmed=False,  # inferred from the running header 'Rev6.3.24'
        title="Walmart Marketplace Terms of Use",
        requires_last_updated=False,
    ),
    # Prohibited-product guides added to the corpus later; dated from the PDF itself.
    RegistryEntry(
        "policy__prohibited-intellectual-property__{date}",
        "policy",
        ("prohibited products policy intellectual property ip",),
    ),
    RegistryEntry(
        "policy__prohibited-recalled-products__{date}",
        "policy",
        ("prohibited products policy recalled products",),
    ),
    RegistryEntry(
        "policy__prohibited-offensive-content__{date}",
        "policy",
        ("prohibited products policy offensive content",),
    ),
    RegistryEntry(
        "policy__prohibited-food-products__{date}",
        "policy",
        ("prohibited products policy food products",),
    ),
    RegistryEntry(
        "policy__prohibited-medical-devices__{date}",
        "policy",
        ("prohibited products policy medicaldevices", "prohibited products policy medical devices"),
    ),
    # Walmart Fulfillment Services documents; also dated from the PDF itself. WFS Fees stays a
    # 'policy': 'fee_schedule' enables percentage rate-type parsing, and these fees are in dollars.
    RegistryEntry("policy__wfs-fees__{date}", "policy", ("wfs fees",)),
    RegistryEntry("guide__wfs-returns-overview__{date}", "guide", ("wfs returns overview",)),
    RegistryEntry(
        "policy__prohibited-drugs-paraphernalia__{date}",
        "policy",
        (
            "prohibited products policy drugs anddrug paraphernalia",
            "prohibited products policy drugs and drug paraphernalia",
        ),
    ),
)

_INDEX: dict[str, RegistryEntry] = {a: e for e in ENTRIES for a in e.aliases}
assert all(e.doc_type in DOC_TYPES for e in ENTRIES)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def find_entry(filename: str) -> RegistryEntry | None:
    """The registry entry for a file, or None when it is not registered (no fallback)."""
    return _INDEX.get(normalise_name(filename))


def lookup(filename: str) -> tuple[RegistryEntry, list[str]]:
    """Return the entry for a file plus warnings. Unknown files become 'policy' + a warning."""
    entry = find_entry(filename)
    if entry is not None:
        return entry, []
    slug = slugify(normalise_name(filename)) or "unnamed"
    fallback = RegistryEntry(
        f"policy__{slug}__{DATE_PLACEHOLDER}",
        "policy",
        (normalise_name(filename),),
        date_confirmed=False,
    )
    return fallback, [f"unknown file {filename!r}: not in registry, defaulted to doc_type 'policy'"]
