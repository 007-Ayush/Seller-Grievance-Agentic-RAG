"""A tiny front-matter reader: flat `key: value` lines between two `---` fences.

No PyYAML (not a dependency): this deliberately supports only what the synthetic corpus uses.
Values may be quoted ('1.0', "text"), `true`/`false` become booleans, empty/`null`/`~` become
None, everything else stays a string (so ISO dates stay '2026-01-15').
"""

import re

_FENCE = "---"
_KEY_VALUE = re.compile(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$")


class FrontMatterError(ValueError):
    """The opening fence has no closing fence, or a line is not `key: value`."""


def _scalar(raw: str) -> str | bool | None:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        inner = value[1:-1]
        return inner.replace("''", "'") if value[0] == "'" else inner.replace('\\"', '"')
    lowered = value.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("", "null", "~"):
        return None
    return value


def split_front_matter(text: str) -> tuple[dict[str, str | bool | None], str, int]:
    """Return (fields, body, body_first_line_number); no front matter -> ({}, text, 1)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != _FENCE:
        return {}, text, 1
    fields: dict[str, str | bool | None] = {}
    for number, line in enumerate(lines[1:], start=2):
        if line.strip() == _FENCE:
            return fields, "\n".join(lines[number:]), number + 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _KEY_VALUE.match(line)
        if not match:
            raise FrontMatterError(f"line {number}: expected 'key: value', got {line[:50]!r}")
        fields[match.group(1)] = _scalar(match.group(2))
    raise FrontMatterError("front matter is not closed by a second '---' line")
