"""Blocks -> chunk *units*: the clause / FAQ pair / table row / paragraph a chunk is made of.

A unit is what the document structure says belongs together, before any size limit is applied:
* a lettered clause with its sub-clauses `(i)`, `(ii)` is one `clause` unit;
* a FAQ question with its answer is one `faq` unit;
* every table row is one `table_row` unit (never merged, never without its headers);
* paragraphs, plain bullets and call-outs are `text` units, which may be merged when tiny.
Headings never become units: they only feed the section path and the clause reference.
"""

from dataclasses import dataclass, field, replace

from rag.chunking.render import NO_HEADERS, render_table_row
from rag.chunking.text import approx_tokens, count_words, tokens_for_words
from rag.parsing.models import Block

FAQ_NO_ANSWER = "faq_no_answer"


@dataclass
class Unit:
    """One piece of structure. `lead` is repeated in front of every piece if `text` is split."""

    kind: str  # clause | faq | table_row | text
    text: str
    section_path: list[str]
    clause_ref: str | None
    page_start: int
    page_end: int
    blocks: list[int]  # indices into ParsedDocument.blocks
    lead: str = ""
    flags: list[str] = field(default_factory=list)
    group: str | None = None  # boilerplate dedup group
    mergeable: bool = False

    @property
    def full_text(self) -> str:
        return self.lead + self.text


def _section(block: Block, preamble: str) -> list[str]:
    """Section path of a block; table-column rows drop their trailing column name."""
    path = list(block.section_path)
    column = block.meta.get("column")
    if block.kind == "table_row" and column and path and path[-1] == column:
        path.pop()
    return path or [preamble]


class _Walker:
    """One pass over the blocks, tracking the open headings' clause references."""

    def __init__(self, blocks: list[Block], preamble: str) -> None:
        self.blocks = blocks
        self.preamble = preamble
        self.headings: list[tuple[int, str | None]] = []  # (level, clause_ref) of open headings
        self.units: list[Unit] = []
        self.index = 0

    def run(self) -> list[Unit]:
        while self.index < len(self.blocks):
            block = self.blocks[self.index]
            if block.kind == "heading":
                self._heading(block)
            elif block.kind == "table_row":
                self._table_row(block)
            elif block.kind == "faq_question":
                self._faq(block)
            elif block.kind == "list_item" and block.meta.get("clause_ref"):
                self._clause(block)
            else:
                self._text(block)
        return self.units

    def _section_ref(self) -> str | None:
        return next((ref for _, ref in reversed(self.headings) if ref), None)

    def _add(
        self,
        kind: str,
        text: str,
        blocks: list[int],
        *,
        clause_ref: str | None = None,
        lead: str = "",
        flags: list[str] | None = None,
        mergeable: bool = False,
    ) -> None:
        """Append a unit for `blocks` (dropped when empty); the first block sets the section."""
        if not (text.strip() or lead):
            return
        covered = [self.blocks[i] for i in blocks]
        self.units.append(
            Unit(
                kind=kind,
                text=text.strip(),
                section_path=_section(covered[0], self.preamble),
                clause_ref=clause_ref or self._section_ref(),
                page_start=min(b.page_start for b in covered),
                page_end=max(b.page_end for b in covered),
                blocks=blocks,
                lead=lead,
                flags=flags or [],
                mergeable=mergeable,
            )
        )

    def _heading(self, block: Block) -> None:
        level = block.meta.get("level", 2)
        while self.headings and self.headings[-1][0] >= level:
            self.headings.pop()
        self.headings.append((level, block.meta.get("clause_ref")))
        self.index += 1

    def _table_row(self, block: Block) -> None:
        text, has_headers = render_table_row(block)
        flags = [] if has_headers else [NO_HEADERS]
        self._add("table_row", text, [self.index], flags=flags)
        self.index += 1

    def _faq(self, question: Block) -> None:
        start, end = self.index, self.index + 1
        while end < len(self.blocks) and self.blocks[end].kind == "faq_answer":
            end += 1
        answers = [self.blocks[i].text.strip() for i in range(start + 1, end)]
        answer = "\n".join(a for a in answers if a)
        lead = f"Q: {question.text.strip()}" + ("\nA: " if answer else "")
        flags = [] if answer else [FAQ_NO_ANSWER]
        self._add("faq", answer, list(range(start, end)), lead=lead, flags=flags)
        self.index = end

    def _clause(self, head: Block) -> None:
        start, end = self.index, self.index + 1
        while end < len(self.blocks) and self._is_subclause(self.blocks[end]):
            end += 1
        text = "\n".join(self.blocks[i].text.strip() for i in range(start, end))
        self._add("clause", text, list(range(start, end)), clause_ref=head.meta["clause_ref"])
        self.index = end

    @staticmethod
    def _is_subclause(block: Block) -> bool:
        return (
            block.kind == "list_item"
            and bool(block.meta.get("clause_ref"))
            and block.meta.get("level", 1) >= 2
        )

    def _text(self, block: Block) -> None:
        text = block.text.strip()
        if block.kind == "callout" and text:
            text = f"{block.meta.get('label', 'Note')}: {text}"
        self._add("text", text, [self.index], mergeable=True)
        self.index += 1


def build_units(blocks: list[Block], preamble: str) -> list[Unit]:
    """Group the blocks of one document into units, in reading order."""
    return _Walker(blocks, preamble).run()


def _fits(first: Unit, second: Unit, min_tokens: int, max_tokens: int) -> bool:
    """May `second` be folded into `first`? Only tiny neighbours of the same section."""
    return (
        first.mergeable
        and second.mergeable
        and first.section_path == second.section_path
        and first.group == second.group
        and approx_tokens(first.text) < min_tokens
        and tokens_for_words(count_words(first.text) + count_words(second.text)) <= max_tokens
    )


def merge_tiny(units: list[Unit], min_tokens: int, max_tokens: int) -> list[Unit]:
    """Fold adjacent tiny text units of one section together, up to `max_tokens`."""
    merged: list[Unit] = []
    for unit in units:
        if merged and _fits(merged[-1], unit, min_tokens, max_tokens):
            previous = merged[-1]
            merged[-1] = replace(
                previous,
                text=f"{previous.text}\n{unit.text}",
                page_start=min(previous.page_start, unit.page_start),
                page_end=max(previous.page_end, unit.page_end),
                blocks=[*previous.blocks, *unit.blocks],
                flags=sorted({*previous.flags, *unit.flags}),
            )
        else:
            merged.append(unit)
    return merged
