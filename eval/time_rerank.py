"""`python -m eval.time_rerank [--model NAME] [--split dev]`: what the reranker costs per query.

Times hybrid retrieval over the split with the reranker off and on (the same embedding cache and
index, so the difference is the cross-encoder). The model load is timed separately and kept out
of the per-query numbers. Retrieval only, no LLM.
"""

import argparse
import sys
import time
from statistics import mean, median

from eval.golden import load_golden
from rag.pipeline import AskError, open_resources, retrieve
from rag.retrieval.rerank import LocalCrossEncoder
from rag.settings import get_settings


def _ms(values: list[float]) -> str:
    return f"mean {mean(values) * 1000:.0f} ms, median {median(values) * 1000:.0f} ms"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.time_rerank", description=__doc__)
    parser.add_argument("--model", default=None, help="default RERANK_MODEL")
    parser.add_argument("--split", choices=["dev", "test", "holdout"], default="dev")
    args = parser.parse_args(argv)
    settings = get_settings()
    model = args.model or settings.rerank_model
    questions = [c.question for c in load_golden() if c.split == args.split]
    try:
        resources = open_resources(settings)
    except AskError as exc:
        print(f"error: {exc}", file=sys.stderr)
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
                found = retrieve(question, resources, config, mode="hybrid")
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
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        resources.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
