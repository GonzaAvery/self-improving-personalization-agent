"""Token accountant. Spec §8.3.

`cl100k_base` is the accounting standard for every provider, including ones that
are not OpenAI models. The count is a property of the exact string. It is not a
vendor invoice, and a provider's self-reported usage cannot undercut it.
"""

from __future__ import annotations

import tiktoken


class TokenAccountant:
    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoder = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        if text == "":
            return 0
        return len(self._encoder.encode(text))
