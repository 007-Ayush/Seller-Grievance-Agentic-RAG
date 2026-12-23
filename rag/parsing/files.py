"""Small shared file helpers: hashing and listing document files in a corpus folder."""

import hashlib
from pathlib import Path

SUPPORTED_SUFFIXES = (".pdf", ".md")
# Folder documentation, not documents. Hidden files (.gitkeep, .DS_Store) are skipped as well.
IGNORED_NAMES = frozenset({"readme.md"})


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_files(folder: Path) -> list[Path]:
    """Every non-hidden, non-README file directly inside `folder` (any suffix), sorted."""
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.name.lower() not in IGNORED_NAMES
    )


def list_documents(folder: Path) -> list[Path]:
    """The parseable documents (.pdf / .md) directly inside `folder`, sorted."""
    return [p for p in list_files(folder) if p.suffix.lower() in SUPPORTED_SUFFIXES]
