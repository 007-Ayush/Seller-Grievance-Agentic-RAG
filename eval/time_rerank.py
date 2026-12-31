"""`python -m eval.time_rerank [--model NAME] [--split dev]`: what the reranker costs per query.

Times hybrid retrieval over the split with the reranker off and on (the same embedding cache and
index, so the difference is the cross-encoder). The model load is timed separately and kept out
of the per-query numbers. Retrieval only, no LLM.
"""

import argparse
import sys
import time
from statistics import mean, median

from eval.golden import DEV, HOLDOUT2, READ_ONLY_SKIP, SPLITS, load_golden
from rag.cli_common import error_exit, open_or_report
from rag.constants import HYBRID
from rag.pipeline import retrieve
from rag.retrieval.rerank import LocalCrossEncoder
from rag.settings import get_settings


def _ms(values: list[float]) -> str:
    return f"mean {mean(values) * 1000:.0f} ms, median {median(values) * 1000:.0f} ms"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.time_rerank", description=__doc__)
    parser.add_argument("--model", default=None, help="default RERANK_MODEL")
    # `holdout2` has never been offered here (the one-shot final split is not for timing runs)
    splits = [split for split in SPLITS if split != HOLDOUT2]
    parser.add_argument("--split", choices=splits, default=DEV)
    args = parser.parse_args(argv)
    settings = get_settings()
    model = args.model or settings.rerank_model
    questions = [
        c.question for c in load_golden(skip_splits=READ_ONLY_SKIP) if c.split == args.split
    ]
    resources = open_or_report(settings)
    if resources is None:
        return 1
    try:
        started = time.perf_counter()
        batch = settings.rerank_batch
        resources.reranker = LocalCrossEncoder(model, settings.model_cache_dir, batch)
        resources.reranker.score("warm up", ["warm up passage"])
        print(f"{model}: load + warm-up {time.perf_counter() - started:.1f} s")
        off = settings.model_copy(update={"rerank_enabled": False})
        on = settings.model_copy(update={"rerank_enabled": True, "rerank_model": model})
        timings: dict[str, list[float]] = {"off": [], "on": []}
        for question in questions:
            for label, config in (("off", off), ("on", on)):
                started = time.perf_counter()
                found = retrieve(question, resources, config, mode=HYBRID)
                timings[label].append(time.perf_counter() - started)
                if found.warnings:
                    print(f"warning: {found.warnings[0]}", file=sys.stderr)
                    return 1
        print(f"{len(questions)} {args.split} questions")
        print(f"  without rerank: {_ms(timings['off'])}")
        print(f"  with rerank:    {_ms(timings['on'])}, max {max(timings['on']) * 1000:.0f} ms")
        cost = (mean(timings["on"]) - mean(timings["off"])) * 1000
        print(f"  rerank cost per query: {cost:.0f} ms")
    except Exception as exc:  # a failed model download is reported, not a traceback
        return error_exit(exc)
    finally:
        resources.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
