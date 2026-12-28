"""Ollama chat provider: one POST to `/api/chat`, standard library only (no extra dependency).

Localhost calls never go through a proxy, so a corporate `HTTP(S)_PROXY` cannot intercept them.
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any

from rag.generation.llm import LLMResult, LLMUnavailable


class OllamaProvider:
    def __init__(
        self,
        host: str,
        default_model: str,
        *,
        num_ctx: int,
        max_tokens: int,
        timeout_s: int,
    ) -> None:
        self.host = host.rstrip("/")
        self.default_model = default_model
        self.num_ctx = num_ctx
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def complete(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> LLMResult:
        model = model or self.default_model
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
        }
        if seed is not None:
            options["seed"] = seed
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": options,
        }
        if schema is not None:
            payload["format"] = schema
        started = time.perf_counter()
        body = self._post("/api/chat", payload, model)
        return LLMResult(
            text=body["message"]["content"],
            model=model,
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=time.perf_counter() - started,
        )

    def _post(self, path: str, payload: dict[str, Any], model: str) -> dict[str, Any]:
        request = urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise self._http_problem(exc, model) from exc
        except TimeoutError as exc:
            raise LLMUnavailable(
                f"Ollama did not answer within {self.timeout_s}s (LLM_TIMEOUT_S); "
                "the model may still be loading, try again"
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMUnavailable(
                f"cannot reach Ollama at {self.host} ({exc.reason}): start it with: ollama serve"
            ) from exc

    def _http_problem(self, exc: urllib.error.HTTPError, model: str) -> LLMUnavailable:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except (ValueError, AttributeError):
            pass
        if exc.code == 404 and "not found" in str(detail).lower():
            return LLMUnavailable(f"model {model!r} is not installed: ollama pull {model}")
        return LLMUnavailable(f"Ollama returned HTTP {exc.code}: {detail}")
