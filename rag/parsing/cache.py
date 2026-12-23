"""The on-disk parse cache: `<doc_id>.json` + `<doc_id>.md` per document.

An output is *fresh* when it was produced from the same source bytes (sha256) by the same
parser and schema version. Anything else is re-parsed. Outputs are matched to a source file
by (file name, sha256), because the output's name is its `doc_id`, which for many PDFs is only
known after parsing (it carries the date printed in the PDF).
"""

import json
from pathlib import Path

from rag.parsing.dispatch import parse_file
from rag.parsing.files import file_sha256
from rag.parsing.models import PARSER_VERSION, SCHEMA_VERSION, ParsedDocument
from rag.parsing.render import to_markdown

CACHED = "cached"
PARSED = "parsed"


def write_outputs(doc: ParsedDocument, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(doc.to_dict(), indent=2, ensure_ascii=False)
    (out_dir / f"{doc.doc_id}.json").write_text(payload + "\n", encoding="utf-8")
    (out_dir / f"{doc.doc_id}.md").write_text(to_markdown(doc), encoding="utf-8")


def load_cache(out_dir: Path) -> list[ParsedDocument]:
    """Every readable parsed JSON in `out_dir` (unreadable files are skipped, not fatal)."""
    docs: list[ParsedDocument] = []
    for path in sorted(out_dir.glob("*.json")) if out_dir.is_dir() else []:
        try:
            docs.append(ParsedDocument.from_dict(json.loads(path.read_text(encoding="utf-8"))))
        except (ValueError, KeyError, TypeError):
            continue
    return docs


def is_current(doc: ParsedDocument) -> bool:
    """Was this output made by the parser and schema we run today?"""
    return doc.parser_version == PARSER_VERSION and doc.schema_version == SCHEMA_VERSION


def find_fresh(cache: list[ParsedDocument], path: Path, sha256: str) -> ParsedDocument | None:
    return next(
        (
            d
            for d in cache
            if d.source_file == path.name and d.source_sha256 == sha256 and is_current(d)
        ),
        None,
    )


def parse_cached(
    path: Path, out_dir: Path, cache: list[ParsedDocument], *, force: bool = False
) -> tuple[ParsedDocument, str]:
    """Return (document, 'cached' | 'parsed'); a fresh parse is written to `out_dir`."""
    if not force and (hit := find_fresh(cache, path, file_sha256(path))) is not None:
        return hit, CACHED
    doc = parse_file(path)
    write_outputs(doc, out_dir)
    return doc, PARSED
