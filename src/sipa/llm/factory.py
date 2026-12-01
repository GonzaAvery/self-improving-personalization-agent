"""Provider construction. Spec §7 and §9.

The hosted provider refuses to build unless the caller passes `allow_paid`.
The CLI sets that only from an explicit `--allow-paid` flag.
"""

from __future__ import annotations

from sipa.config import openai_api_key
from sipa.errors import ProviderError
from sipa.llm.deterministic import DeterministicProvider
from sipa.llm.openai_compatible import OpenAICompatibleProvider
from sipa.llm.provider import LLMProvider


def build_provider(
    name: str,
    *,
    allow_paid: bool = False,
    base_url: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
) -> LLMProvider:
    if name == "deterministic":
        return DeterministicProvider()
    if name == "openai":
        if not allow_paid:
            raise ProviderError(
                "refusing to construct the hosted provider without --allow-paid; "
                "the default path and CI stay on the deterministic interpreter"
            )
        key = openai_api_key()
        if key is None:
            raise ProviderError("SIPA_LLM_API_KEY is not set")
        return OpenAICompatibleProvider(base_url=base_url, api_key=key, model=model)
    raise ProviderError(f"unknown provider {name!r}")
