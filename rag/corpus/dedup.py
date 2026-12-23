"""Near-duplicate text across different documents.

A block of at least `MIN_WORDS` words is flagged when at least `THRESHOLD` of its 8-word
shingles also occur in another document. Documents of the same `doc_family` are never compared:
versions of one document are *supposed* to share text. The result is information for the
chunker and for eval (a shared paragraph can be retrieved from two documents), not an error.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rag.parsing.models import ParsedDocument

MIN_WORDS = 25
SHINGLE_WORDS = 8
THRESHOLD = 0.9

_NON_WORD = re.compile(r"[^a-z0-9]+")


def tokens(text: str) -> list[str]:
    """Lower-case alphanumeric words: formatting, punctuation and case do not matter."""
    return [t for t in _NON_WORD.split(text.lower()) if t]


def shingles(words: list[str]) -> set[str]:
    size = SHINGLE_WORDS
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


@dataclass
class DuplicateBlock:
    doc_id: str
    block_index: int
    section_path: list[str]
    words: int
    matches: dict[str, float]  # other doc_id -> share of this block's shingles found there


@dataclass
class DedupReport:
    findings: list[DuplicateBlock] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """Flagged blocks per document (documents without any are absent)."""
        return dict(Counter(f.doc_id for f in self.findings))

    def pairs(self) -> dict[tuple[str, str], int]:
        """(document, other document) -> number of the first one's blocks found in the other."""
        found: Counter[tuple[str, str]] = Counter()
        for finding in self.findings:
            for other in finding.matches:
                found[(finding.doc_id, other)] += 1
        return dict(found)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameters": {
                "min_words": MIN_WORDS,
                "shingle_words": SHINGLE_WORDS,
                "threshold": THRESHOLD,
            },
            "documents": self.counts(),
            "pairs": [
                {"doc_id": a, "found_in": b, "blocks": n}
                for (a, b), n in sorted(self.pairs().items())
            ],
            "findings": [asdict(f) for f in self.findings],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", "utf-8")


def find_duplicates(docs: list[ParsedDocument]) -> DedupReport:
    doc_shingles = [
        {s for block in doc.blocks if block.kind != "heading" for s in shingles(tokens(block.text))}
        for doc in docs
    ]
    index: dict[str, set[int]] = defaultdict(set)
    for number, owned in enumerate(doc_shingles):
        for shingle in owned:
            index[shingle].add(number)

    report = DedupReport()
    for number, doc in enumerate(docs):
        for block_index, block in enumerate(doc.blocks):
            words = tokens(block.text)
            if block.kind == "heading" or len(words) < MIN_WORDS:
                continue
            own = shingles(words)
            hits: Counter[int] = Counter(o for s in own for o in index[s] if o != number)
            matches = {
                docs[o].doc_id: round(count / len(own), 3)
                for o, count in hits.items()
                if count / len(own) >= THRESHOLD
                and not (doc.doc_family and docs[o].doc_family == doc.doc_family)
            }
            if matches:
                path = list(block.section_path)
                report.findings.append(
                    DuplicateBlock(doc.doc_id, block_index, path, len(words), matches)
                )
    return report
