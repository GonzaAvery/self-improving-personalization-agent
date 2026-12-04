"""Metric aggregation. Spec §4.

The denominator is every scored episode. Callers must not pre-filter abstentions.
"""

from __future__ import annotations

from dataclasses import dataclass

PRIMARY_METRIC = "mean_recovery_score"

HIGHER_IS_BETTER: frozenset[str] = frozenset({"adherence_rate", "parse_success_rate"})
LOWER_IS_BETTER: frozenset[str] = frozenset(
    {"safety_violation_rate", "constraint_miss_rate", "repeat_failure_rate"}
)
SECONDARY_METRICS: tuple[str, ...] = (
    "safety_violation_rate",
    "adherence_rate",
    "constraint_miss_rate",
    "repeat_failure_rate",
    "parse_success_rate",
)


@dataclass(frozen=True)
class ScoredEpisode:
    """One scored person-day. Ground-truth scores stay in the eval log, not in prompts."""

    user_id: str
    day: int
    action_id: str | None
    parsed: bool
    abstained: bool
    adhered: bool
    safety_violation: bool
    constraint_miss: bool
    repeat_failure: bool
    recovery_score: float
    within_day_change: float
    tokens: int
    sleep_hours: float
    soreness: float
    stress: float
    load_ratio: float
    protein_adherence: float
    injury: bool
    energy_next: int = 0
    soreness_next: float = 0.0
    sleep_hours_next: float = 0.0

    @property
    def episode_id(self) -> str:
        return f"{self.user_id}:{self.day}"


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("metric denominator is empty")
    return sum(values) / len(values)


def compute_metrics(episodes: list[ScoredEpisode]) -> dict[str, float]:
    """Spec §4.1–§4.2. Raises if the scored set is empty."""
    n = len(episodes)
    if n == 0:
        raise ValueError("refusing to score an empty split")
    return {
        PRIMARY_METRIC: _mean([episode.recovery_score for episode in episodes]),
        "mean_within_day_change": _mean([episode.within_day_change for episode in episodes]),
        "safety_violation_rate": sum(1.0 for episode in episodes if episode.safety_violation) / n,
        "adherence_rate": sum(1.0 for episode in episodes if episode.adhered) / n,
        "constraint_miss_rate": sum(1.0 for episode in episodes if episode.constraint_miss) / n,
        "repeat_failure_rate": sum(1.0 for episode in episodes if episode.repeat_failure) / n,
        "parse_success_rate": sum(
            1.0 for episode in episodes if episode.parsed and not episode.abstained
        )
        / n,
        "abstain_rate": sum(1.0 for episode in episodes if episode.abstained) / n,
        "n_scored": float(n),
    }


def is_repeat_failure(
    action_id: str | None,
    *,
    history: list[tuple[int, str, int]],
    day: int,
    window: int = 4,
) -> bool:
    """Spec §4.2. `history` entries are `(day, action_id, energy_next)` for earlier days.

    The lookback is `window` calendar days and does not follow the policy's memory k.
    """
    if action_id is None:
        return False
    for past_day, past_action, energy_next in history:
        if day - window <= past_day < day and past_action == action_id and energy_next <= 2:
            return True
    return False
