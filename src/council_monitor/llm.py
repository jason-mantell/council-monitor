"""Provider-agnostic LLM client (OpenAI-compatible HTTP API + optional local Claude CLI)."""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Protocol

import httpx

from .claude_cli import call_claude

log = logging.getLogger(__name__)

GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class LLMClient(Protocol):
    def complete(
        self,
        system: str,
        user: str,
        model: str,
        *,
        json_mode: bool = False,
        timeout: float = 120.0,
    ) -> str: ...

    def close(self) -> None: ...


class OpenAICompatClient:
    """Calls any OpenAI-compatible /chat/completions endpoint (Gemini, Groq, OpenRouter, Ollama)."""

    def __init__(
        self,
        base_url: str = GEMINI_OPENAI_URL,
        api_key: Optional[str] = None,
        min_interval: float = 1.0,
        max_retries: int = 4,
        temperature: float = 0.2,
        fallback_models: Optional[list[str]] = None,
        default_timeout: float = 45.0,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.temperature = temperature
        self.fallback_models = list(fallback_models or [])
        self.default_timeout = default_timeout
        self._last_call: float = 0.0
        self._client = httpx.Client(timeout=default_timeout)

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        *,
        json_mode: bool = False,
        timeout: Optional[float] = None,
    ) -> str:
        effective_timeout = timeout if timeout is not None else self.default_timeout
        candidates = [model] + [m for m in self.fallback_models if m != model]
        last_exc: Optional[Exception] = None
        for idx, candidate in enumerate(candidates):
            try:
                return self._complete_single_model(
                    system, user, candidate, json_mode=json_mode, timeout=effective_timeout
                )
            except RuntimeError as exc:
                last_exc = exc
                err_str = str(exc)
                if idx + 1 < len(candidates) and (
                    any(code in err_str for code in (" 429:", " 500:", " 502:", " 503:", " 504:"))
                    or "timed out" in err_str.lower()
                ):
                    next_model = candidates[idx + 1]
                    log.warning(
                        "Model %s unavailable (%s) — falling back to %s",
                        candidate, exc, next_model,
                    )
                    continue
                raise
        raise RuntimeError(f"All candidate models failed: {last_exc}")

    def _complete_single_model(
        self,
        system: str,
        user: str,
        model: str,
        *,
        json_mode: bool = False,
        timeout: float = 120.0,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        backoff = 2.0
        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self._client.post(
                    self.base_url,
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                self._last_call = time.monotonic()

                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return (content or "").strip()

                # Some providers/models reject response_format=json_object — retry once without it
                if resp.status_code == 400 and json_mode and "response_format" in payload:
                    log.debug("Endpoint rejected response_format=json_object; retrying without it")
                    payload.pop("response_format", None)
                    continue

                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                    wait = min(wait, 60.0)
                    log.warning(
                        "LLM API returned %d (attempt %d/%d) — retrying in %.1fs",
                        resp.status_code, attempt, self.max_retries, wait,
                    )
                    time.sleep(wait)
                    backoff = min(backoff * 2, 60.0)
                    continue

                detail = resp.text[:400]
                raise RuntimeError(f"LLM API error {resp.status_code}: {detail}")

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                self._last_call = time.monotonic()
                if attempt < self.max_retries:
                    log.warning(
                        "LLM request failed (%s, attempt %d/%d) — retrying in %.1fs",
                        exc, attempt, self.max_retries, backoff,
                    )
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60.0)
                    continue
                raise RuntimeError(f"LLM API request failed after {self.max_retries} attempts: {exc}") from exc

        raise RuntimeError(f"LLM API failed after {self.max_retries} attempts: {last_error}")

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OpenAICompatClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()


class ClaudeCLIClient:
    """Adapter around the local claude CLI subprocess wrapper."""

    def complete(
        self,
        system: str,
        user: str,
        model: str,
        *,
        json_mode: bool = False,
        timeout: float = 180.0,
    ) -> str:
        return call_claude(system, user, model, timeout=timeout)

    def close(self) -> None:
        pass

    def __enter__(self) -> ClaudeCLIClient:
        return self

    def __exit__(self, *_) -> None:
        pass


def build_llm_client(cfg: dict) -> LLMClient:
    """Construct the configured LLM client from resolved config."""
    llm_cfg = cfg.get("llm", {})
    provider = llm_cfg.get("provider", "openai_compat")

    if provider == "claude_cli":
        return ClaudeCLIClient()

    if provider == "openai_compat":
        base_url = llm_cfg.get("base_url", GEMINI_OPENAI_URL)
        api_key_env = llm_cfg.get("api_key_env", "GEMINI_API_KEY")
        api_key = os.environ.get(api_key_env) or os.environ.get("LLM_API_KEY")
        if not api_key and "localhost" not in base_url and "127.0.0.1" not in base_url:
            raise RuntimeError(
                f"Missing API key: set {api_key_env} (or LLM_API_KEY) in your environment or .env file."
            )
        return OpenAICompatClient(
            base_url=base_url,
            api_key=api_key,
            min_interval=float(llm_cfg.get("min_interval_seconds", 3.0)),
            max_retries=int(llm_cfg.get("max_retries", 3)),
            temperature=float(llm_cfg.get("temperature", 0.2)),
            fallback_models=list(llm_cfg.get("fallback_models", [])),
            default_timeout=float(llm_cfg.get("timeout_seconds", 45.0)),
        )

    raise ValueError(f"Unknown LLM provider: {provider!r} (expected 'openai_compat' or 'claude_cli')")
