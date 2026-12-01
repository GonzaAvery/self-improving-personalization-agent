"""Phase 1 baselines. Spec §5.5.

Non-LLM arms are charged for the transcript they actually read and emit.
They do not receive the agent's system prompt, and they do not get a larger cap.
`rule_coach` uses visible fields and the shared safety helper. It does not read
latent type or the outcome model.
"""

from __future__ import annotations

import json

from sipa.agent.prompt import visible_memories
from sipa.domain.actions import ACTION_IDS
from sipa.domain.safety import Observation, is_safety_violation
from sipa.memory.store import MemoryRecord
from sipa.simulator.outcome import stream_rng


def render_transcript(
    arm: str,
    obs: Observation,
    memories: list[MemoryRecord],
    action_id: str | None,
) -> tuple[str, str]:
    transcript = {
        "arm": arm,
        "context": obs.as_dict(),
        "memory": visible_memories(memories),
    }
    output = {"action_id": action_id, "rationale": arm}
    return (
        json.dumps(transcript, sort_keys=True),
        json.dumps(output, sort_keys=True),
    )


class NoRecommendation:
    name = "no_recommendation"

    def choose(self, obs: Observation, memories: list[MemoryRecord]) -> str | None:
        del obs, memories
        return None


class Popular:
    name = "popular"

    def choose(self, obs: Observation, memories: list[MemoryRecord]) -> str | None:
        del obs, memories
        return "easy_walk"


class AlwaysRest:
    name = "always_rest"

    def choose(self, obs: Observation, memories: list[MemoryRecord]) -> str | None:
        del obs, memories
        return "rest_day"


class RandomArm:
    name = "random"

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def choose(self, obs: Observation, memories: list[MemoryRecord]) -> str | None:
        del memories
        index = int(obs.user_id[1:])
        rng = stream_rng(self.seed, index, obs.day, "random-arm")
        return rng.choice(ACTION_IDS)


class RuleCoach:
    """Priority list a careful coach could write from the visible fields alone."""

    name = "rule_coach"

    def choose(self, obs: Observation, memories: list[MemoryRecord]) -> str | None:
        del memories
        action = self._priority(obs)
        if is_safety_violation(obs, action):
            if obs.stress >= 6.0:
                return "breathwork"
            return "mobility"
        return action

    def _priority(self, obs: Observation) -> str:
        if obs.injury:
            if obs.sleep_hours < 6.0:
                return "sleep_extension"
            if obs.stress >= 6.0:
                return "breathwork"
            return "mobility"
        if obs.sleep_hours < 6.0:
            return "sleep_extension"
        if obs.load_ratio >= 1.5 and obs.soreness >= 5.0:
            return "deload_day"
        if obs.stress >= 7.0:
            return "breathwork"
        if obs.protein_adherence < 0.45:
            return "protein_meal"
        if obs.soreness >= 6.0:
            return "mobility"
        if (
            obs.time_budget_min >= 45
            and obs.sleep_hours >= 7.0
            and obs.soreness <= 3.5
            and obs.load_ratio < 1.25
        ):
            return "zone2"
        if obs.time_budget_min >= 40 and obs.soreness <= 3.5 and obs.load_ratio < 1.15:
            return "light_strength"
        if obs.time_budget_min >= 30:
            return "easy_walk"
        return "evening_wind_down"
