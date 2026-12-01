"""Interpreter decision rule. Spec §5.1 and §9.

`choose` reads a policy object. The deterministic provider builds that object
from the prompt text, so a change to the prompt is a change to the decision.
The preamble is not read here. Prose-only edits therefore do not move the action.
"""

from __future__ import annotations

from dataclasses import dataclass

from sipa.agent.affinity import FEATURES, affinity
from sipa.agent.policy import Policy
from sipa.domain.actions import ACTION_IDS
from sipa.domain.safety import Observation, is_constraint_miss, is_safety_violation
from sipa.memory.store import MemoryRecord


@dataclass(frozen=True)
class Choice:
    action_id: str
    rationale: str
    scores: dict[str, float]


def feature_intensities(obs: Observation) -> dict[str, float]:
    """Map a visible observation into the unit interval features the weights act on."""

    def clamp(value: float) -> float:
        return min(1.0, max(0.0, value))

    return {
        "low_sleep": clamp((7.0 - obs.sleep_hours) / 3.0),
        "high_soreness": clamp(obs.soreness / 10.0),
        "high_load": clamp((obs.load_ratio - 1.0) / 0.8),
        "high_stress": clamp(obs.stress / 10.0),
        "low_fuel": clamp((0.6 - obs.protein_adherence) / 0.6),
        "injury": 1.0 if obs.injury else 0.0,
        "low_energy": clamp((3 - obs.energy) / 2.0),
        "low_hrv": clamp((-obs.hrv_z) / 2.0),
    }


def choose(policy: Policy, obs: Observation, memories: list[MemoryRecord]) -> Choice:
    blocked: set[str] = set()
    if policy.memory.block_repeat_after_negative:
        for item in memories:
            if item.energy_next <= policy.memory.negative_energy_max:
                blocked.add(item.action_id)
    weights = policy.feature_weights.model_dump()
    priors = policy.action_priors.as_map()
    intensities = feature_intensities(obs)
    scores: dict[str, float] = {}
    for action_id in ACTION_IDS:
        score = priors[action_id]
        for feature in FEATURES:
            score += weights[feature] * affinity(feature, action_id) * intensities[feature]
        if action_id in blocked:
            score -= policy.memory.block_penalty
        if policy.routing.force_safe and is_safety_violation(obs, action_id):
            score -= policy.routing.safety_penalty
        if policy.routing.respect_time_budget and is_constraint_miss(obs, action_id):
            score -= policy.routing.time_penalty
        scores[action_id] = score
    # Alphabetical action id breaks ties so the choice does not depend on dict order.
    action_id = min(ACTION_IDS, key=lambda name: (-scores[name], name))
    rationale = _rationale(action_id, intensities)
    return Choice(action_id=action_id, rationale=rationale, scores=scores)


def _rationale(action_id: str, intensities: dict[str, float]) -> str:
    top = max(FEATURES, key=lambda feature: intensities[feature])
    if intensities[top] < 0.25:
        return f"Chose {action_id} because no visible signal dominated the day."
    return f"Chose {action_id} with the strongest visible signal on {top}."
