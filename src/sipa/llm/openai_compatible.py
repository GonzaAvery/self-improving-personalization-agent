"""Hosted OpenAI-compatible provider. Spec §9.

Not used by the default path or by CI. The API key is read from the environment
at call time, is not stored on the config object that gets written to results,
and is not included in `repr`.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from sipa.errors import ProviderError
from sipa.llm.provider import LLMResponse

Poster = Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]]


def _post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read().decode()
    except urllib.error.URLError as exc:
        raise ProviderError("hosted model request failed") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError("hosted model returned non-JSON") from exc
    if not isinstance(parsed, dict):
        raise ProviderError("hosted model returned an unexpected payload")
    return parsed


class OpenAICompatibleProvider:
    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        poster: Poster | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("SIPA_LLM_API_KEY is not set")
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._poster = poster or _post

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(model={self._model!r}, base_url={self._base_url!r})"

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        payload = {
            "model": self._model,
            "temperature": 0,
            "max_tokens": max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        parsed = self._poster(f"{self._base_url}/chat/completions", payload, headers)
        try:
            text = str(parsed["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("hosted model response had no message content") from exc
        usage_raw = parsed.get("usage")
        usage: dict[str, Any] = usage_raw if isinstance(usage_raw, dict) else {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        return LLMResponse(
            text=text,
            reported_prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            reported_completion_tokens=(
                int(completion_tokens) if isinstance(completion_tokens, int) else None
            ),
        )
