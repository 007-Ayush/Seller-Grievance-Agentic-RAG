"""Command-line pieces shared by the `rag` and `eval` tools: common flags, settings, error exit.

One place for the switches (`--no-rerank`, `--no-floor`, ...) so every tool spells and documents
them the same way, and for the 'could not open the resources' exit that four tools share.
"""

import argparse
import sys

from rag.constants import EXPAND_MODES
from rag.pipeline import AskError, AskResources, open_resources
from rag.settings import RagSettings, get_settings


def add_expand_flags(parser: argparse.ArgumentParser) -> None:
    """`--expand procedural|always|off` and its alias `--no-expand` (shared with rag.ask)."""
    parser.add_argument(
        "--expand",
        choices=EXPAND_MODES,
        default=None,
        help="hybrid step expansion: only for how-to questions (default), always, or off",
    )
    parser.add_argument("--no-expand", action="store_true", help="same as --expand off")


def expand_override(args: argparse.Namespace) -> str | None:
    """The explicit expansion choice from the flags, or None to use the settings."""
    return "off" if args.no_expand else args.expand


def add_gate_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-gate` (shared with rag.ask): do not apply the confidence gate (hybrid only)."""
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="hybrid: do not apply the confidence gate (abstain when the evidence is weak)",
    )


def add_rerank_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-rerank` (shared with rag.ask, eval.run): keep the RRF order (hybrid only)."""
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="hybrid: do not rerank with the cross-encoder (keep the RRF order)",
    )


def add_floor_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-floor` (shared with rag.ask, eval.run): do not apply the relevance floor."""
    parser.add_argument(
        "--no-floor",
        action="store_true",
        help="basic and hybrid: do not block unrelated questions (hard relevance floor)",
    )


def add_sufficiency_flag(parser: argparse.ArgumentParser) -> None:
    """`--no-sufficiency` (rag.ask, eval.run): show the model's verdict but keep its claims."""
    parser.add_argument(
        "--no-sufficiency",
        action="store_true",
        help="prompts with a verdict (answer_v7+): a 'no' is only displayed, claims are kept",
    )


def settings_for(args: argparse.Namespace) -> RagSettings:
    """The settings with the command-line switches applied (`--no-rerank`, `--no-floor`, ...)."""
    settings = get_settings()
    if getattr(args, "no_rerank", False):
        settings = settings.model_copy(update={"rerank_enabled": False})
    if getattr(args, "no_floor", False):
        settings = settings.model_copy(update={"retrieval_floor_enabled": False})
    if getattr(args, "no_sufficiency", False):
        settings = settings.model_copy(update={"sufficiency_abstain": False})
    return settings


def error_exit(exc: Exception) -> int:
    """Print `error: <message>` to stderr and return the exit code 1 (the tools' failure code)."""
    print(f"error: {exc}", file=sys.stderr)
    return 1


def open_or_report(settings: RagSettings) -> AskResources | None:
    """Open the index, embedder and LLM, or print the `AskError` like `error_exit` and give None.

    The caller returns 1 on None, and otherwise owns the resources (`resources.close()`).
    """
    try:
        return open_resources(settings)
    except AskError as exc:
        error_exit(exc)
        return None
