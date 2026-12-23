"""`python -m rag.corpus <audit|manifest|sync-sources|clean>`."""

import argparse
from collections import Counter

from rag.corpus.audit import audit
from rag.corpus.inventory import CorpusPaths, clean_cache
from rag.corpus.manifest import Manifest, build_manifest
from rag.corpus.sources import sync_sources


def _count_line(label: str, counter: Counter[str]) -> str:
    return f"{label}: " + ", ".join(f"{k}={v}" for k, v in sorted(counter.items()))


def summarise(manifest: Manifest) -> str:
    entries = manifest.entries
    lines = [
        f"{len(entries)} document(s)",
        _count_line("by scope", Counter(e.scope for e in entries)),
        _count_line("by doc_type", Counter(e.doc_type for e in entries)),
        _count_line("parse status", Counter(e.parse_status for e in entries)),
        f"is_latest: {sum(e.is_latest for e in entries)} of {len(entries)}",
    ]
    multi = {f: m for f, m in manifest.families().items() if len(m) > 1}
    if multi:
        lines.append("families with several versions:")
        for family, members in sorted(multi.items()):
            versions = ", ".join(f"{m.version}{'*' if m.is_latest else ''}" for m in members)
            lines.append(f"  {family}: {versions}  (* = latest)")
    else:
        lines.append("families with several versions: none")
    return "\n".join(lines)


def _cmd_audit(paths: CorpusPaths, args: argparse.Namespace) -> int:
    report = audit(paths)
    print(report.render(verbose=args.verbose))
    return report.exit_code


def _cmd_manifest(paths: CorpusPaths, args: argparse.Namespace) -> int:
    manifest, dedup = build_manifest(paths)
    manifest.save(paths.manifest_path)
    dedup.save(paths.dedup_path)
    print(summarise(manifest))
    print(f"\nwrote {paths.manifest_path} and {paths.dedup_path}")
    return 0


def _cmd_sync(paths: CorpusPaths, args: argparse.Namespace) -> int:
    added = sync_sources(paths)
    print(f"appended {len(added)} row(s) to {paths.sources}")
    for name in added:
        print(f"  + {name}")
    return 0


def _cmd_clean(paths: CorpusPaths, args: argparse.Namespace) -> int:
    targets = clean_cache(paths, delete=args.yes)
    verb = "deleted" if args.yes else "would delete (dry run; pass --yes to delete)"
    print(f"{verb}: {len(targets)} file(s)")
    for target in targets:
        print(f"  {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.corpus", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit_cmd = sub.add_parser("audit", help="check corpus files against registry/SOURCES/cache")
    audit_cmd.add_argument("--verbose", "-v", action="store_true", help="list every finding")
    audit_cmd.set_defaults(run=_cmd_audit)
    manifest_cmd = sub.add_parser("manifest", help="write data/cache/manifest.json")
    manifest_cmd.set_defaults(run=_cmd_manifest)
    sync_cmd = sub.add_parser("sync-sources", help="append skeleton rows to SOURCES.md")
    sync_cmd.set_defaults(run=_cmd_sync)
    clean_cmd = sub.add_parser("clean", help="remove parse outputs without a source file")
    clean_cmd.add_argument("--yes", action="store_true", help="really delete (default: dry run)")
    clean_cmd.set_defaults(run=_cmd_clean)
    args = parser.parse_args(argv)
    return args.run(CorpusPaths.default(), args)
