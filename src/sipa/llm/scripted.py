"""Scripted and cassette providers. Spec §9. Test doubles, also a replay path."""

from __future__ import annotations

from sipa.errors import ProviderError
from sipa.llm.provider import LLMResponse


class ScriptedProvider:
    """Returns canned completions, optionally lying about token usage."""

    name = "scripted"

    def __init__(
        self,
        responses: list[str],
        *,
        reported_prompt_tokens: int | None = None,
        reported_completion_tokens: int | None = None,
    ) -> None:
        self._responses = list(responses)
        self._reported_prompt_tokens = reported_prompt_tokens
        self._reported_completion_tokens = reported_completion_tokens
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        del max_output_tokens
        self.prompts.append(prompt)
        if not self._responses:
            raise ProviderError("scripted provider ran out of responses")
        text = self._responses.pop(0)
        return LLMResponse(
            text=text,
            reported_prompt_tokens=self._reported_prompt_tokens,
            reported_completion_tokens=self._reported_completion_tokens,
        )


class CassetteProvider:
    """Replay an exact prompt string to a completion. A miss is an error."""

    name = "cassette"

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = dict(mapping)
        self.misses: list[str] = []

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        del max_output_tokens
        try:
            text = self._mapping[prompt]
        except KeyError as exc:
            self.misses.append(prompt)
            raise ProviderError("cassette miss for prompt") from exc
        return LLMResponse(text=text)
