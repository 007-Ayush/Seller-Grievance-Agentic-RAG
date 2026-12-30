"""What can be shown while a JSON answer is still being written.

`progress(text)` reads the JSON streamed so far (schema: optional `sufficiency{verdict, reason}`,
`claims[{text, citations, quote}]`, `not_covered[]`, `missing_info[]`) and returns the verdict
(once its closing quote has arrived) and the claim texts seen: finished claims in full and
the claim being written cut off where the stream is. It is a pure, forgiving reader: incomplete
strings and escapes, whitespace and any key order are fine, and malformed input never raises (you
get what was readable before the problem). Nothing here is checked against the sources; the real
answer is only built from the complete reply.
"""

from dataclasses import dataclass, field

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_SPACE = " \t\r\n"
_LITERAL_END = _SPACE + ",]}"


@dataclass(frozen=True)
class PartialClaim:
    text: str
    in_progress: bool  # the claim's object is not closed yet, so more may still arrive


@dataclass(frozen=True)
class StreamProgress:
    claims: list[PartialClaim] = field(default_factory=list)
    verdict: str | None = None  # 'yes' / 'partly' / 'no' as soon as it is complete (answer_v7+)
    reason: str = ""  # the verdict's reason, cut off where the stream is

    @property
    def completed(self) -> int:
        return sum(not claim.in_progress for claim in self.claims)


class _Stop(Exception):
    """The text ended (or went wrong) here: keep what was read so far."""


@dataclass
class _Entry:
    text: str = ""
    done: bool = False


def _join(chars: list[str]) -> str:
    # \ud83d\ude00 arrives as two surrogate escapes; fuse pairs, replace a lone half for now.
    return "".join(chars).encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class _Reader:
    def __init__(self, text: str) -> None:
        self.s = text
        self.i = 0
        self.claims: list[_Entry] = []
        self.verdict: str | None = None
        self.reason = ""

    def peek(self) -> str:
        while self.i < len(self.s) and self.s[self.i] in _SPACE:
            self.i += 1
        if self.i >= len(self.s):
            raise _Stop
        return self.s[self.i]

    def string(self) -> tuple[str, bool]:
        """Decode the string whose opening quote is at `i`: (text so far, closing quote seen)."""
        self.i += 1
        out: list[str] = []
        while self.i < len(self.s):
            char = self.s[self.i]
            if char == '"':
                self.i += 1
                return _join(out), True
            if char != "\\":
                out.append(char)
                self.i += 1
                continue
            if self.i + 1 >= len(self.s):
                break  # a lone backslash at the very end
            escape = self.s[self.i + 1]
            if escape == "u":
                digits = self.s[self.i + 2 : self.i + 6]
                if len(digits) < 4:
                    break  # \uXXXX not complete yet
                try:
                    out.append(chr(int(digits, 16)))
                except ValueError:
                    raise _Stop from None
                self.i += 6
            else:
                out.append(_ESCAPES.get(escape, escape))
                self.i += 2
        return _join(out), False

    def literal(self) -> None:
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in _LITERAL_END:
            self.i += 1
        if self.i == start:
            raise _Stop  # not a value at all

    def value(self) -> None:
        """Skip one value of any type."""
        char = self.peek()
        if char == "{":
            self.obj(None)
        elif char == "[":
            self.array(None)
        elif char == '"':
            if not self.string()[1]:
                raise _Stop
        else:
            self.literal()

    def array(self, kind: str | None) -> None:
        self.i += 1
        while True:
            char = self.peek()
            if char == "]":
                self.i += 1
                return
            if char == ",":
                self.i += 1
            elif kind == "claims" and char == "{":
                self.obj("claim")
            else:
                self.value()

    def obj(self, kind: str | None) -> None:
        entry = _Entry() if kind == "claim" else None
        if entry is not None:
            self.claims.append(entry)
        self.i += 1
        while True:
            char = self.peek()
            if char == "}":
                self.i += 1
                break
            if char == ",":
                self.i += 1
                continue
            if char != '"':
                raise _Stop
            key, closed = self.string()
            if not closed or self.peek() != ":":
                raise _Stop
            self.i += 1
            char = self.peek()
            if kind == "root" and key == "claims" and char == "[":
                self.array("claims")
            elif kind == "root" and key == "sufficiency" and char == "{":
                self.obj("sufficiency")
            elif kind == "sufficiency" and key in ("verdict", "reason") and char == '"':
                value, closed = self.string()
                if key == "reason":
                    self.reason = value
                elif closed:
                    self.verdict = value.strip().lower()
                if not closed:
                    raise _Stop
            elif entry is not None and key == "text" and char == '"':
                entry.text, closed = self.string()
                if not closed:
                    raise _Stop
            else:
                self.value()
        if entry is not None:
            entry.done = True


def progress(text: str) -> StreamProgress:
    """The claims readable in `text` so far (never raises)."""
    start = text.find("{")
    if start < 0:
        return StreamProgress()
    reader = _Reader(text)
    reader.i = start
    try:
        reader.obj("root")
    except (_Stop, RecursionError):
        pass
    return StreamProgress(
        [PartialClaim(e.text, not e.done) for e in reader.claims if e.text],
        reader.verdict,
        reader.reason,
    )
