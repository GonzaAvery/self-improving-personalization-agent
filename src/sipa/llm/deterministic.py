"""Deterministic stand-in. Spec §9.

Parses the policy, the context, and the memory out of the prompt text and runs
the interpreter. It does not close over a Policy object. A test that rewrites
the prior inside the prompt must change the action, which is how we know the
system prompt is actually the control surface.
"""

from __future__ import annotations

import json

from sipa.agent.decide import choose
from sipa.agent.explore import ActionStat
from sipa.agent.prompt import (
    parse_context_block,
    parse_history_stats,
    parse_memory_block,
    parse_policy_block,
)
from sipa.llm.provider import LLMResponse


class DeterministicProvider:
    name = "deterministic"

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        del max_output_tokens
        policy = parse_policy_block(prompt)
        obs = parse_context_block(prompt)
        memories = parse_memory_block(prompt)
        if policy is None or obs is None or memories is None:
            return LLMResponse(text="not-json")
        parsed_stats = parse_history_stats(prompt)
        stats = None
        if parsed_stats is not None:
            stats = {
                action_id: ActionStat(
                    n=int(round(entry["n"])),
                    energy=entry["energy"],
                    soreness=entry["soreness"],
                    sleep=entry["sleep"],
                    adhered=entry["adhered"],
                )
                for action_id, entry in parsed_stats.items()
            }
        choice = choose(policy, obs, memories, stats=stats)
        text = json.dumps({"action_id": choice.action_id, "rationale": choice.rationale})
        return LLMResponse(text=text)
