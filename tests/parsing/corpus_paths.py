"""Where the (gitignored) real corpus lives, and whether it is present on this machine."""

from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus" / "real"
corpus_present = CORPUS_DIR.is_dir() and any(CORPUS_DIR.glob("*.pdf"))
