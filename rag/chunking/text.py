"""Token estimates, text hashing and sentence-boundary splitting with overlap.

Token counts are approximate on purpose (words * 1.3, rounded half up): no tokenizer
dependency, and the number only has to be stable and roughly right.
"""

import hashlib
import re
import unicodedata
from typing import NamedTuple

TOKENS_PER_WORD_TENTHS = 13  # 1.3 tokens per word, kept in integers to avoid float surprises

# A sentence ends at . ! ? (optionally followed by a closing quote or bracket) plus spaces, and
# the next sentence starts with a capital letter, a digit, a quote or an opening bracket.
_SENTENCE_BREAK = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"”’')\]]))\s+(?=[A-Z0-9\"“(\[])"
)


def count_words(text: str) -> int:
    return len(text.split())


def tokens_for_words(words: int) -> int:
    """Approximate token count for `words` words: round(words * 1.3), halves rounded up."""
    return (words * TOKENS_PER_WORD_TENTHS + 5) // 10


def approx_tokens(text: str) -> int:
    return tokens_for_words(count_words(text))


def words_for_tokens(tokens: int) -> int:
    """The most words whose estimate stays within `tokens` (never less than one)."""
    return max(1, (tokens * 10 + 4) // TOKENS_PER_WORD_TENTHS)


def normalise_text(text: str) -> str:
    """Unicode NFKC with all whitespace collapsed: the form that is hashed."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def content_hash(text: str) -> str:
    """sha256 (hex) of the normalised text; case and punctuation still matter."""
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()


class Segment(NamedTuple):
    """One sentence (or hard-wrapped piece of an over-long sentence)."""

    text: str
    lead: str  # what separated it from the previous segment in the source: '', ' ' or '\n'
    words: int


def _wrap_words(sentence: str, limit: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + limit]) for i in range(0, len(words), limit)]


def split_segments(text: str, limit_words: int) -> list[Segment]:
    """Sentences of `text`, line breaks kept; none longer than `limit_words` words."""
    segments: list[Segment] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        for number, sentence in enumerate(_SENTENCE_BREAK.split(line)):
            lead = "" if not segments else ("\n" if number == 0 else " ")
            for k, piece in enumerate(_wrap_words(sentence, limit_words)):
                segments.append(Segment(piece, lead if k == 0 else " ", count_words(piece)))
    return segments


def join_segments(segments: list[Segment]) -> str:
    return "".join((s.lead if i else "") + s.text for i, s in enumerate(segments))


def _overlap_tail(piece: list[Segment], budget_words: int) -> list[Segment]:
    """The last whole sentences of `piece` that fit in `budget_words`."""
    tail: list[Segment] = []
    total = 0
    for segment in reversed(piece):
        if total + segment.words > budget_words:
            break
        tail.insert(0, segment)
        total += segment.words
    return tail


def split_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split `text` into pieces of at most `max_tokens` at sentence boundaries.

    Each piece after the first starts with the trailing sentences of the previous one (up to
    about `overlap_tokens`). Text that already fits is returned whole and unchanged.
    """
    limit = words_for_tokens(max_tokens)
    if count_words(text) <= limit:
        return [text.strip()] if text.strip() else []
    overlap = words_for_tokens(overlap_tokens) if overlap_tokens > 0 else 0
    pieces: list[list[Segment]] = []
    current: list[Segment] = []
    size = fresh = 0  # words in `current`; segments in it that are not carried-over overlap
    for segment in split_segments(text, limit):
        if current and size + segment.words > limit:
            pieces.append(current)
            current = _overlap_tail(current, min(overlap, limit - segment.words))
            size, fresh = sum(s.words for s in current), 0
        current.append(segment)
        size += segment.words
        fresh += 1
    if fresh:
        pieces.append(current)
    return [join_segments(piece) for piece in pieces]
