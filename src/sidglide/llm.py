"""A small, fast client for OpenAI-compatible chat endpoints (NVIDIA's API, llama.cpp, Ollama, vLLM, ...).

- Keeps one pooled HTTP connection per endpoint, so each step skips the TLS handshake.
- Retries rate limits (429) and server errors with backoff, honouring Retry-After.
- Falls through to the next endpoint (for example a local model) when one fails, and remembers which one worked.
- Never puts the API key in errors, logs or reprs.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from sidglide.config import Endpoint

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_SECRET_RE = re.compile(
    r"(nvapi-[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9_\-\.]{8,})"
)


def redact(text: str) -> str:
    return _SECRET_RE.sub("[redacted]", text)


class LLMError(RuntimeError):
    """Every configured endpoint failed."""


@dataclass
class ChatResult:
    text: str
    endpoint: str
    model: str
    latency: float
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Failure:
    endpoint: str
    reason: str


class _NonRetryable(Exception):
    pass


class ChatClient:
    def __init__(
        self,
        endpoints: Sequence[Endpoint],
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff: float = 0.5,
        max_backoff: float = 8.0,
        cooldown: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not endpoints:
            raise ValueError("at least one endpoint is required")
        self.endpoints = list(endpoints)
        self.max_retries = max(0, max_retries)
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.cooldown = cooldown
        self._sleep = sleep
        self._clock = clock
        self._down_until: dict[str, float] = {}
        self._preferred: str | None = None
        self._clients: dict[str, httpx.Client] = {}
        for ep in self.endpoints:
            headers = {"Accept": "application/json"}
            if ep.api_key:
                headers["Authorization"] = f"Bearer {ep.api_key}"
            self._clients[ep.name] = httpx.Client(
                base_url=ep.base_url,
                headers=headers,
                timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
                transport=transport,
            )

    def __repr__(self) -> str:
        names = ", ".join(f"{e.name}:{e.model}" for e in self.endpoints)
        return f"ChatClient({names})"

    def close(self) -> None:
        for c in self._clients.values():
            c.close()

    def __enter__(self) -> ChatClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- public API -------------------------------------------------------------------------------------------

    def ordered_endpoints(self) -> list[Endpoint]:
        """Endpoints to try, best first: the last one that worked, then the rest; ones cooling down go last."""
        now = self._clock()
        eps = sorted(self.endpoints, key=lambda e: 0 if e.name == self._preferred else 1)
        up = [e for e in eps if self._down_until.get(e.name, 0) <= now]
        down = [e for e in eps if self._down_until.get(e.name, 0) > now]
        return up + down

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 400,
        temperature: float = 0.1,
        extra: dict[str, Any] | None = None,
        reasoning: bool | None = None,
    ) -> ChatResult:
        """Send a chat request, trying each endpoint in turn.

        `reasoning` switches thinking on or off. Nemotron on NVIDIA's API takes this from /think or /no_think in the
        system prompt; local servers (llama.cpp, vLLM) also get chat_template_kwargs, which Qwen-style templates read;
        Gemini gets reasoning_effort ("high" with thinking on, otherwise the endpoint's low setting).
        """
        failures: list[_Failure] = []
        for ep in self.ordered_endpoints():
            ep_extra = dict(extra or {})
            if reasoning is not None and ep.name == "local":
                ep_extra.setdefault("chat_template_kwargs", {"enable_thinking": reasoning})
            if reasoning is not None and ep.reasoning_effort:
                ep_extra.setdefault("reasoning_effort", "high" if reasoning else ep.reasoning_effort)
            try:
                result = self._chat_one(ep, messages, max_tokens, temperature, ep_extra)
            except (_NonRetryable, LLMError, httpx.HTTPError) as exc:
                failures.append(_Failure(ep.name, redact(str(exc))))
                self._down_until[ep.name] = self._clock() + self.cooldown
                continue
            self._preferred = ep.name
            self._down_until.pop(ep.name, None)
            return result
        detail = "; ".join(f"{f.endpoint}: {f.reason}" for f in failures)
        raise LLMError(f"All model endpoints failed. {detail}")

    def list_models(self, endpoint: Endpoint | None = None) -> list[str]:
        ep = endpoint or self.endpoints[0]
        resp = self._clients[ep.name].get("/models")
        if resp.status_code != 200:
            raise LLMError(f"{ep.name}: listing models failed with HTTP {resp.status_code}: {_short_body(resp)}")
        data = resp.json().get("data", [])
        return sorted(str(m.get("id")) for m in data if isinstance(m, dict) and m.get("id"))

    # ---- internals --------------------------------------------------------------------------------------------

    def _chat_one(self, ep, messages, max_tokens, temperature, extra) -> ChatResult:
        body: dict[str, Any] = {
            "model": ep.model,
            "messages": messages,
            "max_tokens": max(max_tokens, ep.min_tokens),
            "temperature": temperature,
            "stream": False,
        }
        if extra:
            body.update(extra)
        client = self._clients[ep.name]
        last_reason = "no attempt made"
        for attempt in range(self.max_retries + 1):
            start = self._clock()
            try:
                resp = client.post("/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_reason = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    self._sleep(self._delay(attempt, None))
                    continue
                raise LLMError(redact(last_reason)) from None
            latency = self._clock() - start
            if resp.status_code == 200:
                return self._parse(ep, resp, latency)
            last_reason = f"HTTP {resp.status_code}: {_short_body(resp)}"
            if resp.status_code in RETRYABLE_STATUS and attempt < self.max_retries:
                self._sleep(self._delay(attempt, resp.headers.get("retry-after")))
                continue
            raise _NonRetryable(redact(last_reason))
        raise LLMError(redact(last_reason))

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(self.max_backoff, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(self.max_backoff, self.backoff * (2**attempt))

    @staticmethod
    def _parse(ep: Endpoint, resp: httpx.Response, latency: float) -> ChatResult:
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            text = msg.get("content")
            if isinstance(text, list):  # some servers return content parts
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            if not text:
                # Reasoning models sometimes leave content empty and put everything in reasoning_content.
                text = msg.get("reasoning_content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise _NonRetryable(f"unexpected response shape: {_short_body(resp)}") from exc
        if not isinstance(text, str) or not text.strip():
            raise _NonRetryable("model returned an empty reply")
        return ChatResult(text=text, endpoint=ep.name, model=str(data.get("model") or ep.model), latency=latency,
                          usage=data.get("usage") or {})


def _short_body(resp: httpx.Response, limit: int = 300) -> str:
    try:
        body = resp.text
    except Exception:  # pragma: no cover - defensive
        return "<unreadable body>"
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error") or parsed.get("detail") or parsed.get("message")
            if isinstance(err, dict):
                err = err.get("message") or err
            if err:
                body = str(err)
    except ValueError:
        pass
    body = " ".join(body.split())
    return redact(body[:limit])
