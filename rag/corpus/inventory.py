"""What is on disk: corpus files, the parse cache, and how the two line up.

`gather` is the one place that scans the corpus folders and joins each file to its parsed
output. The manifest and the audit both read this, so they cannot disagree about the facts.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from rag.constants import DOC_SCOPES, REAL, SYNTHETIC
from rag.parsing.cache import is_current, load_cache
from rag.parsing.files import SUPPORTED_SUFFIXES, file_sha256, list_files
from rag.parsing.frontmatter import FrontMatterError, split_front_matter
from rag.parsing.md_parser import derive_family
from rag.parsing.models import ParsedDocument
from rag.parsing.registry import RegistryEntry, find_entry, lookup

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPE_DIRS = DOC_SCOPES  # one folder per scope, named after it

# Cache states of one source file.
FRESH = "fresh"  # same bytes, same parser and schema version
OUTDATED = "outdated"  # same bytes (or a pre-hash output), older parser or schema
STALE = "stale"  # the source changed after it was parsed
MISSING = "missing"  # never parsed

_FIXED_DATE = re.compile(r"__(\d{4}-\d{2}-\d{2})$")
_EXTS = (".json", ".md")


@dataclass(frozen=True)
class CorpusPaths:
    root: Path
    sources: Path
    cache: Path

    @classmethod
    def default(cls) -> "CorpusPaths":
        root = REPO_ROOT / "data"
        return cls(root / "corpus", REPO_ROOT / "SOURCES.md", root / "cache")

    @classmethod
    def under(cls, base: Path) -> "CorpusPaths":
        """A self-contained layout below `base` (used by tests)."""
        return cls(base / "corpus", base / "SOURCES.md", base / "cache")

    @property
    def parsed_dir(self) -> Path:
        return self.cache / "parsed"

    @property
    def manifest_path(self) -> Path:
        return self.cache / "manifest.json"

    @property
    def dedup_path(self) -> Path:
        return self.cache / "dedup_report.json"


@dataclass(frozen=True)
class Identity:
    """Best-known identity of a file: from its parsed output, else from front matter/registry."""

    doc_id: str
    doc_type: str
    doc_family: str
    title: str
    date: str | None


@dataclass
class FileFacts:
    path: Path
    folder: str  # the corpus folder it sits in: 'real' | 'synthetic'
    sha256: str
    size_bytes: int
    front_matter: dict[str, object] | None = None  # Markdown only ({} when it has none)
    front_matter_error: str | None = None
    registry: RegistryEntry | None = None  # PDFs only
    cached: ParsedDocument | None = None
    cache_state: str = MISSING

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def suffix(self) -> str:
        return self.path.suffix.lower()

    @property
    def rel(self) -> str:
        return f"{self.folder}/{self.name}"

    @property
    def supported(self) -> bool:
        return self.suffix in SUPPORTED_SUFFIXES

    @property
    def declared_scope(self) -> str:
        """What the file says it is (a Markdown file must declare `synthetic: true`)."""
        fields = self.front_matter or {}
        return SYNTHETIC if self.suffix == ".md" and fields.get("synthetic") is True else REAL

    def identity(self) -> Identity:
        if self.cached is not None:
            doc = self.cached
            date = doc.effective_date or doc.last_updated
            return Identity(doc.doc_id, doc.doc_type, doc.doc_family, doc.title, date)
        fields = self.front_matter or {}
        if self.suffix == ".md":
            doc_id = str(fields.get("doc_id") or self.path.stem)
            family = str(fields.get("doc_family") or derive_family(doc_id))
            date = fields.get("effective_date")
            return Identity(
                doc_id,
                str(fields.get("doc_type") or ""),
                family,
                str(fields.get("title") or self.path.stem),
                date if isinstance(date, str) else None,
            )
        entry = self.registry or lookup(self.name)[0]
        fixed = _FIXED_DATE.search(entry.canonical_name)  # None while the date comes from the PDF
        title = entry.title or self.path.stem
        date = fixed.group(1) if fixed else None
        return Identity(entry.doc_id(None), entry.doc_type, entry.short_name, title, date)

    def canonical_filename(self) -> str | None:
        """`<doc_type>__<short-name>__<date><suffix>`, or None when the date is not known yet."""
        ident = self.identity()
        if not (ident.doc_type and ident.doc_family and ident.date):
            return None
        return f"{ident.doc_type}__{ident.doc_family}__{ident.date}{self.suffix}"


@dataclass
class Inventory:
    files: list[FileFacts] = field(default_factory=list)
    cache: list[ParsedDocument] = field(default_factory=list)
    orphans: list[ParsedDocument] = field(default_factory=list)  # outputs with no source file


def _read_front_matter(path: Path) -> tuple[dict[str, object], str | None]:
    try:
        fields, _, _ = split_front_matter(path.read_text(encoding="utf-8"))
    except (FrontMatterError, UnicodeDecodeError) as exc:
        return {}, str(exc)
    return dict(fields), None


def _match_cache(
    cache: list[ParsedDocument], name: str, sha: str
) -> tuple[ParsedDocument | None, str]:
    candidates = [d for d in cache if d.source_file == name]
    same = [d for d in candidates if d.source_sha256 in (sha, "")]
    fresh = next((d for d in same if is_current(d) and d.source_sha256 == sha), None)
    if fresh is not None:
        return fresh, FRESH
    if same:
        return same[0], OUTDATED
    if candidates:
        return candidates[0], STALE
    return None, MISSING


def _facts(path: Path, folder: str, cache: list[ParsedDocument]) -> FileFacts:
    sha = file_sha256(path)
    facts = FileFacts(path, folder, sha, path.stat().st_size)
    if facts.suffix == ".md":
        facts.front_matter, facts.front_matter_error = _read_front_matter(path)
    elif facts.suffix == ".pdf":
        facts.registry = find_entry(path.name)
    facts.cached, facts.cache_state = _match_cache(cache, path.name, sha)
    return facts


def _find_orphans(files: list[FileFacts], cache: list[ParsedDocument]) -> list[ParsedDocument]:
    """Outputs whose source file is gone, or that a fresh re-parse of the same file replaced."""
    by_name = {f.name: f for f in files}
    orphans: list[ParsedDocument] = []
    for doc in cache:
        facts = by_name.get(doc.source_file)
        if facts is None:
            orphans.append(doc)
        elif facts.cache_state == FRESH and facts.cached is not doc:
            orphans.append(doc)  # a fresh re-parse of the same file replaced it
    return orphans


def gather(paths: CorpusPaths) -> Inventory:
    cache = load_cache(paths.parsed_dir)
    files = [
        _facts(path, folder, cache)
        for folder in SCOPE_DIRS
        for path in list_files(paths.root / folder)
    ]
    return Inventory(files, cache, _find_orphans(files, cache))


def orphan_outputs(paths: CorpusPaths, orphans: list[ParsedDocument]) -> list[Path]:
    """The cache files (`.json` and `.md`) that belong to `orphans` and exist on disk."""
    candidates = [paths.parsed_dir / f"{d.doc_id}{ext}" for d in orphans for ext in _EXTS]
    return [p for p in candidates if p.exists()]


def clean_cache(paths: CorpusPaths, *, delete: bool = False) -> list[Path]:
    """List parse outputs that have no matching source file; delete them only if asked."""
    targets = orphan_outputs(paths, gather(paths).orphans)
    if delete:
        for target in targets:
            target.unlink()
    return targets
