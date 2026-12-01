"""Provider interface. Spec §9.

The harness is the only caller that should invoke `complete` during an
evaluation. Arms do not hold a provider; they receive a guarded completion
function so every call is charged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    reported_prompt_tokens: int | None = None
    reported_completion_tokens: int | None = None


class LLMProvider(Protocol):
    name: str

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        """Return a completion for the exact prompt string."""
