"""Audit the corpus folders against the registry, SOURCES.md and the parse cache.

ERROR means the corpus is not safe to ingest (exit code 1); WARN is something to fix by hand
when convenient; INFO is for your attention only. `docs/data-management.md` explains each code.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from rag.constants import REAL, SYNTHETIC
from rag.corpus.dedup import find_duplicates
from rag.corpus.inventory import (
    MISSING,
    OUTDATED,
    STALE,
    CorpusPaths,
    FileFacts,
    Inventory,
    gather,
)
from rag.corpus.manifest import dedup_inputs
from rag.corpus.sources import SourceRow, is_placeholder, read_sources
from rag.parsing.md_parser import REQUIRED_FIELDS
from rag.parsing.models import DOC_TYPES

ERROR, WARN, INFO = "ERROR", "WARN", "INFO"
_ORDER = {ERROR: 0, WARN: 1, INFO: 2}
_SHOWN = 4  # findings listed per code unless verbose
_NAMED = 2  # documents named in a duplicate-blocks finding


@dataclass(frozen=True)
class Finding:
    level: str
    code: str
    subject: str
    message: str


def _error(code: str, subject: str, message: str) -> Finding:
    return Finding(ERROR, code, subject, message)


def _warn(code: str, subject: str, message: str) -> Finding:
    return Finding(WARN, code, subject, message)


def _info(code: str, subject: str, message: str) -> Finding:
    return Finding(INFO, code, subject, message)


@dataclass
class AuditReport:
    findings: list[Finding] = field(default_factory=list)
    file_count: int = 0

    def count(self, level: str) -> int:
        return sum(1 for f in self.findings if f.level == level)

    def codes(self, level: str) -> list[str]:
        return sorted({f.code for f in self.findings if f.level == level})

    @property
    def exit_code(self) -> int:
        return 1 if self.count(ERROR) else 0

    def render(self, verbose: bool = False) -> str:
        grouped: dict[tuple[str, str], list[Finding]] = defaultdict(list)
        for f in self.findings:
            grouped[(f.level, f.code)].append(f)
        lines = [f"Corpus audit: {self.file_count} file(s)"]
        for level, code in sorted(grouped, key=lambda k: (_ORDER[k[0]], k[1])):
            items = grouped[(level, code)]
            lines.append(f"\n{level} {code} ({len(items)})")
            shown = items if verbose else items[:_SHOWN]
            lines += [f"  {f.subject}: {f.message}" for f in shown]
            if len(shown) < len(items):
                lines.append(f"  ... {len(items) - len(shown)} more (use --verbose)")
        lines.append(
            f"\nSummary: {self.count(ERROR)} error(s), {self.count(WARN)} warning(s), "
            f"{self.count(INFO)} info"
        )
        return "\n".join(lines)


def _blank(value: object) -> bool:
    return value is None or value == ""


def _front_matter_gaps(facts: FileFacts) -> list[str]:
    fields = facts.front_matter or {}
    gaps = [name for name in REQUIRED_FIELDS if _blank(fields.get(name))]
    doc_type = fields.get("doc_type")
    if doc_type and doc_type not in DOC_TYPES:
        gaps.append(f"doc_type (unknown value {doc_type!r})")
    return gaps


def _identity_findings(facts: FileFacts) -> list[Finding]:
    """Scope, front matter and registry checks for one file."""
    rel, out = facts.rel, []
    if not facts.supported:
        return [_error("unsupported-file-type", rel, f"cannot parse {facts.suffix or 'no suffix'}")]
    if facts.declared_scope != facts.folder:
        message = f"{facts.declared_scope} document sits in the {facts.folder}/ folder"
        out.append(_error("scope-mismatch", rel, message))
    if facts.front_matter_error:
        out.append(_error("front-matter", rel, facts.front_matter_error))
    if facts.suffix == ".md" and SYNTHETIC in (facts.declared_scope, facts.folder):
        if gaps := _front_matter_gaps(facts):
            out.append(_error("front-matter-fields", rel, f"missing: {', '.join(gaps)}"))
    elif facts.registry is None:
        out.append(_error("unknown-doc", rel, "no registry entry (rag/parsing/registry.py)"))
    return out


def _naming_findings(facts: FileFacts) -> list[Finding]:
    suggested = facts.canonical_filename()
    if suggested is None or suggested == facts.name:
        return []
    return [_warn("non-canonical-name", facts.rel, f"rename to {suggested}")]


def _sources_findings(facts: FileFacts, row: SourceRow | None) -> list[Finding]:
    if row is None:
        return [_error("sources-row-missing", facts.rel, "no row in SOURCES.md")]
    if facts.declared_scope == SYNTHETIC:
        return []  # fictional documents have no origin to record
    out = []
    if is_placeholder(row.source_url):
        out.append(_warn("source-url-todo", facts.rel, "Source URL is TODO or blank"))
    if not row.terms_ok:
        out.append(_warn("terms-unchecked", facts.rel, "terms of use not marked Y"))
    return out


def _date_confirmed(facts: FileFacts) -> bool:
    if facts.cached is not None:
        return facts.cached.date_confirmed
    return facts.registry.date_confirmed if facts.registry else True


def _file_findings(facts: FileFacts, row: SourceRow | None) -> list[Finding]:
    out = _identity_findings(facts)
    if not facts.supported:
        return out
    out += _naming_findings(facts)
    out += _sources_findings(facts, row)
    if not _date_confirmed(facts):
        out.append(_warn("date-unconfirmed", facts.rel, "date is inferred, not printed"))
    doc = facts.cached
    if doc is not None and doc.scope == REAL and not doc.local_only:
        out.append(_error("local-only-violation", facts.rel, "real document is not local_only"))
    return out


def _cache_findings(inventory: Inventory) -> list[Finding]:
    out = []
    for facts in inventory.files:
        if not facts.supported:
            continue
        if facts.cache_state == STALE:
            out.append(_error("cache-source-changed", facts.rel, "file changed after parsing"))
        elif facts.cache_state == OUTDATED:
            out.append(_warn("cache-outdated", facts.rel, "parsed by an older parser or schema"))
        elif facts.cache_state == MISSING:
            out.append(_info("not-parsed", facts.rel, "no parse output yet"))
    for doc in inventory.orphans:
        message = f"output of {doc.source_file!r} has no matching source (run: clean)"
        out.append(_warn("stale-cache-output", doc.doc_id, message))
    return out


def _group(files: list[FileFacts], key: Callable[[FileFacts], str]) -> dict[str, list[FileFacts]]:
    grouped: dict[str, list[FileFacts]] = defaultdict(list)
    for facts in files:
        if facts.supported:
            grouped[key(facts)].append(facts)
    return grouped


def _collision_findings(files: list[FileFacts]) -> list[Finding]:
    out = []
    for group in _group(files, lambda f: f.sha256).values():
        names = ", ".join(f.rel for f in group)
        if len(group) > 1:
            out += [_error("duplicate-file", f.rel, f"same sha256 as: {names}") for f in group]
    for doc_id, group in _group(files, lambda f: f.identity().doc_id).items():
        names = ", ".join(f.rel for f in group)
        if len(group) > 1:
            out += [_error("doc-id-collision", f.rel, f"{doc_id!r} also: {names}") for f in group]
    return out


def _orphan_rows(inventory: Inventory, rows: dict[str, SourceRow]) -> list[Finding]:
    present = {f.name for f in inventory.files}
    return [
        _info("sources-row-orphan", name, "SOURCES.md row has no file in the corpus")
        for name in sorted(set(rows) - present)
    ]


def _dedup_findings(inventory: Inventory) -> list[Finding]:
    report = find_duplicates(dedup_inputs(inventory))
    others: dict[str, set[str]] = defaultdict(set)
    for finding in report.findings:
        others[finding.doc_id].update(finding.matches)
    out = []
    for doc_id, n in sorted(report.counts().items()):
        names = sorted(others[doc_id])
        more = f" (+{len(names) - _NAMED} more)" if len(names) > _NAMED else ""
        where = ", ".join(names[:_NAMED]) + more
        out.append(_info("duplicate-blocks", doc_id, f"{n} block(s) also in: {where}"))
    return out


def audit(paths: CorpusPaths) -> AuditReport:
    inventory = gather(paths)
    rows = read_sources(paths.sources).by_file()
    findings: list[Finding] = []
    for facts in inventory.files:
        findings += _file_findings(facts, rows.get(facts.name))
    findings += _collision_findings(inventory.files)
    findings += _cache_findings(inventory)
    findings += _orphan_rows(inventory, rows)
    findings += _dedup_findings(inventory)
    return AuditReport(findings, len(inventory.files))
