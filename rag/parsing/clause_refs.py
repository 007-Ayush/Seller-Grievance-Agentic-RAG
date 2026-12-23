"""Clause references for numbered headings: '3' for "3. Content", '3.C' for "C. Prohibited".

Shared by the PDF and Markdown parsers so a heading is numbered the same way in both. The
reference is built from the heading hierarchy: a lettered heading is qualified by the nearest
numbered heading above it (at a shallower level).
"""

import re

from rag.parsing.models import Block

# "3. Title" -> '3'; "2.1 Title" -> '2.1'. A bare "10 Tips" has no dot and is not numbering.
_NUMBER = re.compile(r"^(?:(\d{1,2})\.|(\d{1,2}(?:\.\d{1,2})+))\s+\S")
_LETTER = re.compile(r"^([A-Z])\.\s+\S")


class HeadingRefs:
    """Feed headings in document order; get back each heading's clause reference (or None)."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []  # (heading level, clause_ref) of open ancestors

    def ref_for(self, level: int, text: str) -> str | None:
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        number = _NUMBER.match(text)
        letter = _LETTER.match(text)
        if number:
            ref = number.group(1) or number.group(2)
        elif letter:
            parent = self._stack[-1][1] if self._stack else ""
            ref = f"{parent}.{letter.group(1)}" if parent else letter.group(1)
        else:
            return None
        self._stack.append((level, ref))
        return ref

    @property
    def current(self) -> str:
        """Reference of the innermost numbered heading ('' when there is none yet)."""
        return self._stack[-1][1] if self._stack else ""


def annotate_headings(blocks: list[Block]) -> None:
    """Add `meta['clause_ref']` to every numbered heading block (in place)."""
    refs = HeadingRefs()
    for block in blocks:
        if block.kind != "heading":
            continue
        ref = refs.ref_for(block.meta.get("level", 2), block.text)
        if ref:
            block.meta["clause_ref"] = ref
