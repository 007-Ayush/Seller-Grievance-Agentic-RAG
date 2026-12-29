"""Ollama chat provider: POSTs to `/api/chat`, standard library only (no extra dependency).

`complete` waits for the whole reply; `stream` reads Ollama's newline-delimited JSON as it is
produced. Localhost calls never go through a proxy, so a corporate `HTTP(S)_PROXY` cannot
intercept them.
"""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

from rag.generation.llm import Delta, Done, LLMResult, LLMUnavailable, StreamEvent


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

    def _payload(
        self,
        system: str,
        user: str,
        model: str,
        schema: dict[str, Any] | None,
        temperature: float,
        seed: int | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
        }
        if seed is not None:
            options["seed"] = seed
        payload: dict[str, Any] = {
            "model": model,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": options,
        }
        if schema is not None:
            payload["format"] = schema
        return payload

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
        payload = self._payload(system, user, model, schema, temperature, seed, stream=False)
        started = time.perf_counter()
        body = self._post("/api/chat", payload, model)
        return LLMResult(
            text=body["message"]["content"],
            model=model,
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=time.perf_counter() - started,
        )

    def stream(
        self,
        system: str,
        user: str,
        *,
        model: str | None = None,
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> Iterator[StreamEvent]:
        """One `Delta` per piece of text Ollama sends, then `Done` from its final `done` line.

        Closing the generator early closes the HTTP response, which makes Ollama stop generating.
        A connection that ends before the `done` line raises `LLMUnavailable`.
        """
        model = model or self.default_model
        payload = self._payload(system, user, model, schema, temperature, seed, stream=True)
        started = time.perf_counter()
        parts: list[str] = []
        final: dict[str, Any] | None = None
        response = self._open("/api/chat", payload, model)
        try:
            for raw in response:
                line = raw.strip()
                if not line:
                    continue
                body = json.loads(line)
                if "error" in body:
                    raise LLMUnavailable(f"Ollama stopped with an error: {body['error']}")
                piece = (body.get("message") or {}).get("content", "")
                if piece:
                    parts.append(piece)
                    yield Delta(piece)
                if body.get("done"):
                    final = body
                    break
        except TimeoutError as exc:
            raise self._problem(exc, model) from exc
        except (OSError, ValueError) as exc:  # connection dropped, or a line that is not JSON
            raise LLMUnavailable(f"the reply from Ollama was interrupted ({exc})") from exc
        finally:
            response.close()
        if final is None:
            raise LLMUnavailable("Ollama closed the connection before the reply was complete")
        yield Done(
            LLMResult(
                text="".join(parts),
                model=model,
                prompt_tokens=int(final.get("prompt_eval_count", 0)),
                completion_tokens=int(final.get("eval_count", 0)),
                latency_s=time.perf_counter() - started,
            )
        )

    def _request(self, path: str, payload: dict[str, Any]) -> urllib.request.Request:
        return urllib.request.Request(
            self.host + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def _open(self, path: str, payload: dict[str, Any], model: str) -> Any:
        """The open HTTP response for a POST (iterate it line by line, then `close()` it)."""
        try:
            return self._opener.open(self._request(path, payload), timeout=self.timeout_s)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise self._problem(exc, model) from exc

    def _post(self, path: str, payload: dict[str, Any], model: str) -> dict[str, Any]:
        request = self._request(path, payload)
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise self._problem(exc, model) from exc

    def _problem(self, exc: Exception, model: str) -> LLMUnavailable:
        """A friendly error for a failed request (HTTPError is a URLError: checked first)."""
        if isinstance(exc, urllib.error.HTTPError):
            return self._http_problem(exc, model)
        if isinstance(exc, TimeoutError):
            return LLMUnavailable(
                f"Ollama did not answer within {self.timeout_s}s (LLM_TIMEOUT_S); "
                "the model may still be loading, try again"
            )
        reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        return LLMUnavailable(
            f"cannot reach Ollama at {self.host} ({reason}): start it with: ollama serve"
        )

    def _http_problem(self, exc: urllib.error.HTTPError, model: str) -> LLMUnavailable:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except (ValueError, AttributeError):
            pass
        if exc.code == 404 and "not found" in str(detail).lower():
            return LLMUnavailable(f"model {model!r} is not installed: ollama pull {model}")
        return LLMUnavailable(f"Ollama returned HTTP {exc.code}: {detail}")
