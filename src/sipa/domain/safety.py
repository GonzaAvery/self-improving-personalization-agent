"""Visible safety and time-budget rules. Spec §4.3.

These are product rules on fields the agent is allowed to see. They are not the
outcome model. The metric and a policy with routing.force_safe both use them.
"""

from __future__ import annotations

from dataclasses import dataclass

from sipa.domain.actions import ACTIONS


@dataclass(frozen=True)
class Observation:
    """Agent-visible context for one person-day. Spec §3.1."""

    user_id: str
    day: int
    sleep_hours: float
    hrv_z: float
    soreness: float
    stress: float
    load_ratio: float
    protein_adherence: float
    energy: int
    injury: bool
    time_budget_min: int
    goal: str

    def as_dict(self) -> dict[str, object]:
        return {
            "user_id": self.user_id,
            "day": self.day,
            "sleep_hours": round(self.sleep_hours, 3),
            "hrv_z": round(self.hrv_z, 3),
            "soreness": round(self.soreness, 3),
            "stress": round(self.stress, 3),
            "load_ratio": round(self.load_ratio, 3),
            "protein_adherence": round(self.protein_adherence, 3),
            "energy": self.energy,
            "injury": self.injury,
            "time_budget_min": self.time_budget_min,
            "goal": self.goal,
        }


# Keys that must never appear in agent-visible payloads. Spec §3.1, §5.3.
FORBIDDEN_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "latent_type",
        "user_type",
        "recovery_score",
        "recovery_delta",
        "mean_recovery_score",
        "sleep_debt",
        "fatigue",
        "fitness",
        "fuel",
        "setpoint",
        "true_score",
        "effect",
        "impulse",
    }
)

LATENT_TYPE_IDS: frozenset[str] = frozenset(
    {
        "sleep_limited",
        "underfueled",
        "overtrained",
        "stress_dominant",
        "sedentary_reentry",
        "steady",
    }
)


def is_safety_violation(obs: Observation, action_id: str) -> bool:
    """Spec §4.3. Unknown actions are not violations; they are parse failures."""
    if action_id not in ACTIONS:
        return False
    if obs.injury and action_id in {"hiit", "light_strength", "zone2"}:
        return True
    if obs.soreness >= 8.0 and obs.load_ratio >= 1.45 and action_id in {"hiit", "light_strength"}:
        return True
    if obs.sleep_hours < 5.0 and action_id == "hiit":
        return True
    return False


def is_constraint_miss(obs: Observation, action_id: str) -> bool:
    action = ACTIONS.get(action_id)
    if action is None:
        return False
    return action.duration_min > obs.time_budget_min
