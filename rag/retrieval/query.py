"""Query normalisation: append the policy terms for the seller's wording, deterministically.

Sellers say "reverify" where the documents say "appeal" or "reinstate". The rules in
`synonyms.toml` (data, not code) add the document terms to the search text. The question is never
rewritten: `search_text` is the original followed by the added words. No LLM is involved.
"""

import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rag.constants import HYBRID

RULES_PATH = Path(__file__).with_name("synonyms.toml")
MAX_ADDED_WORDS = 12
_WORD = re.compile(r"[\w-]+")
# How-to wording: the answer is probably a numbered procedure (see rag.retrieval.siblings).
_PROCEDURAL = re.compile(
    r"(?<![a-z0-9])(?:how (?:do|can|should) i|how to|steps?|step by step|process|procedure"
    r"|what do i need to do|re-?verify|reinstate|reactivate)(?![a-z0-9])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Rule:
    triggers: tuple[str, ...]
    adds: tuple[str, ...]  # words, in the order they are appended
    note: str | None
    ambiguous: bool
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class AppliedRule:
    trigger: str  # the wording that fired the rule
    terms: list[str]  # the words this rule actually added (the 12-word cap may trim them)
    note: str | None
    ambiguous: bool


@dataclass(frozen=True)
class NormalizedQuery:
    original: str
    search_text: str  # original + ' ' + the added words (or just the original)
    applied: list[AppliedRule]

    @property
    def added_terms(self) -> list[str]:
        return self.search_text[len(self.original) :].split()

    @property
    def interpretations(self) -> list[str]:
        """The notes of the rules that fired, each once, in rule order."""
        return list(dict.fromkeys(rule.note for rule in self.applied if rule.note))

    @property
    def ambiguous(self) -> bool:
        return any(rule.ambiguous for rule in self.applied)


def unchanged(text: str) -> NormalizedQuery:
    return NormalizedQuery(text, text, [])


def _boundary_pattern(triggers: list[str]) -> re.Pattern[str]:
    phrases = sorted((" ".join(t.lower().split()) for t in triggers), key=len, reverse=True)
    alternatives = "|".join(re.escape(phrase) for phrase in phrases)
    return re.compile(rf"(?<![a-z0-9])(?:{alternatives})(?![a-z0-9])")


@lru_cache(maxsize=4)
def load_rules(path: Path = RULES_PATH) -> tuple[Rule, ...]:
    """Read the rule file; a malformed rule raises ValueError naming the rule."""
    with path.open("rb") as handle:
        entries = tomllib.load(handle).get("rule", [])
    rules = []
    for number, entry in enumerate(entries, start=1):
        triggers, adds = entry.get("triggers"), entry.get("adds")
        valid = isinstance(triggers, list) and triggers and isinstance(adds, str) and adds.strip()
        if not valid:
            raise ValueError(
                f"{path.name}: rule {number} needs `triggers` (a list) and `adds` (text)"
            )
        rules.append(
            Rule(
                tuple(triggers),
                tuple(adds.split()),
                entry.get("note"),
                bool(entry.get("ambiguous", False)),
                _boundary_pattern(triggers),
            )
        )
    return tuple(rules)


def normalize_query(text: str, rules: tuple[Rule, ...] | None = None) -> NormalizedQuery:
    """`text` plus the policy terms its wording calls for (at most 12 added words in total)."""
    rules = load_rules() if rules is None else rules
    lowered = " ".join(text.lower().split())
    seen = set(_WORD.findall(lowered))  # words already in the question are not added again
    added: list[str] = []
    applied: list[AppliedRule] = []
    for rule in rules:
        match = rule.pattern.search(lowered)
        if match is None:
            continue
        new_terms = []
        for word in rule.adds:
            if word.lower() not in seen and len(added) + len(new_terms) < MAX_ADDED_WORDS:
                seen.add(word.lower())
                new_terms.append(word)
        added.extend(new_terms)
        applied.append(AppliedRule(match.group(0), new_terms, rule.note, rule.ambiguous))
    search_text = f"{text} {' '.join(added)}" if added else text
    return NormalizedQuery(text, search_text, applied)


def is_procedural(question: str) -> bool:
    """True for how-to wording ("how do I...", "steps", "process", "reverify"...)."""
    return bool(_PROCEDURAL.search(" ".join(question.split())))


def query_for_mode(text: str, mode: str, enabled: bool = True) -> NormalizedQuery:
    """The query to search with: normalised for hybrid, untouched for basic (the baseline)."""
    return normalize_query(text) if enabled and mode == HYBRID else unchanged(text)
