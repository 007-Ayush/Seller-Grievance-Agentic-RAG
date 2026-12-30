"""The LLM reply cache: reads can be switched off while writes continue (honest latency runs)."""

from pathlib import Path

from rag.generation import CachedLLM, FakeLLM


def test_cache_without_reads_calls_the_provider_every_time_but_still_stores(
    tmp_path: Path,
) -> None:
    provider = FakeLLM(['{"ok": true}'])
    path = tmp_path / "llm.sqlite3"
    live = CachedLLM(provider, path, default_model="m", options={}, read=False)
    first = live.complete("system", "user")
    second = live.complete("system", "user")
    assert len(provider.calls) == 2  # the second identical call was not served from the cache
    assert not first.cached and not second.cached
    live.close()

    replay = CachedLLM(provider, path, default_model="m", options={})  # normal reads
    assert replay.complete("system", "user").cached  # ...but the live reply had been stored
    assert len(provider.calls) == 2
    replay.close()

    off_path = tmp_path / "off.sqlite3"
    off = CachedLLM(
        provider, off_path, default_model="m", options={}, read=False, write=False
    )
    off.complete("system", "user")
    off.close()
    later = CachedLLM(provider, off_path, default_model="m", options={})
    assert not later.complete("system", "user").cached  # 'off' stored nothing
    later.close()
