"""Versioned policy, the control surface of the agent. Spec §5.1 and §6.2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from sipa.domain.actions import ACTION_IDS
from sipa.errors import SipaError


class FeatureWeights(BaseModel):
    low_sleep: float = 0.2
    high_soreness: float = 0.2
    high_load: float = 0.2
    high_stress: float = 0.2
    low_fuel: float = 0.2
    injury: float = 0.2
    low_energy: float = 0.2
    low_hrv: float = 0.2


class ActionPriors(BaseModel):
    sleep_extension: float = 0.4
    evening_wind_down: float = 0.4
    protein_meal: float = 0.4
    hydration: float = 0.4
    deload_day: float = 0.4
    rest_day: float = 0.4
    mobility: float = 0.4
    breathwork: float = 0.4
    easy_walk: float = 0.4
    zone2: float = 0.4
    light_strength: float = 0.4
    hiit: float = 0.4

    def as_map(self) -> dict[str, float]:
        return self.model_dump()


class MemoryRules(BaseModel):
    lookback: int = Field(ge=0, le=20)
    mode: Literal["recency", "hybrid"] = "recency"
    block_repeat_after_negative: bool = False
    block_penalty: float = 0.0
    negative_energy_max: int = 2
    # Penalty on the single most recent action. Habituation makes an immediate
    # repeat weaker; this is the policy's response. 0 leaves the choice alone.
    repeat_last_penalty: float = Field(default=0.0, ge=0.0, le=6.0)


class Exploration(BaseModel):
    """Seeded, bounded exploration over safe in-budget actions.

    The coin and the UCB tie-break are a pure function of `(seed, user_id, day)`.
    `epsilon` and `max_explores` are the budget: at most `max_explores` days per
    person can leave the greedy action, and never more than 20% of days in
    expectation. Exploratory actions are executed and scored. There is no
    unscored probe.
    """

    enabled: bool = False
    epsilon: float = Field(default=0.0, ge=0.0, le=0.20)
    ucb_c: float = Field(default=0.0, ge=0.0, le=1.5)
    learning_rate: float = Field(default=0.0, ge=0.0, le=3.0)
    seed: int = 20261130
    max_explores: int = Field(default=4, ge=0, le=8)
    offsets: dict[str, float] = Field(default_factory=dict)
    person_action: dict[str, str] = Field(default_factory=dict)
    person_bonus: float = Field(default=0.0, ge=0.0, le=2.0)

    def uses_history(self) -> bool:
        """Whether the prompt should carry the visible outcome summary."""
        return (
            self.enabled
            or self.learning_rate > 0.0
            or self.ucb_c > 0.0
            or bool(self.offsets)
            or bool(self.person_action)
        )


class Routing(BaseModel):
    force_safe: bool = False
    respect_time_budget: bool = False
    safety_penalty: float = 0.0
    time_penalty: float = 0.0


class Policy(BaseModel):
    version: str
    notes: str = ""
    preamble: str
    feature_weights: FeatureWeights
    action_priors: ActionPriors
    memory: MemoryRules
    routing: Routing
    exploration: Exploration = Field(default_factory=Exploration)
    max_output_tokens: int = Field(default=80, ge=1, le=2000)

    def behavior_dict(self) -> dict[str, object]:
        """Identity of the control surface. Version labels and notes are excluded."""
        behavior = self.model_dump(mode="json")
        behavior.pop("version", None)
        behavior.pop("notes", None)
        return behavior

    def content_hash(self) -> str:
        canonical = json.dumps(self.behavior_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def load_policy(path: Path) -> Policy:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SipaError(f"{path} did not contain a policy mapping")
    policy = Policy.model_validate(raw)
    missing = [
        action_id for action_id in ACTION_IDS if action_id not in policy.action_priors.as_map()
    ]
    if missing:
        raise SipaError(f"policy is missing priors for {missing}")
    return policy


def dump_policy(policy: Policy) -> str:
    return yaml.safe_dump(policy.model_dump(mode="json"), sort_keys=False)
