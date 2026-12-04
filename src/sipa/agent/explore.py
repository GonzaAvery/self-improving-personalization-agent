"""Seeded exploration over the visible history. Spec §5.1.

This module does not import the simulator. The coin is a hash of the policy
seed, the user id, and the day, so a rollout is reproducible and does not
depend on call order. Unsafe actions are never exploratory candidates.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

from sipa.domain.actions import ACTION_IDS, ACTIONS
from sipa.domain.safety import Observation, is_constraint_miss, is_safety_violation
from sipa.memory.store import MemoryRecord

# Visible proxy. Not the recovery score. Energy is 1–5, soreness and sleep are
# the next-day proxies already stored in memory.
_ENERGY_SCALE = 0.20
_SORENESS_SCALE = 0.03
_SLEEP_SCALE = 0.02
_ADHERE_SCALE = 0.10


@dataclass(frozen=True)
class ActionStat:
    n: int
    energy: float
    soreness: float
    sleep: float
    adhered: float


def explore_rng(seed: int, user_id: str, day: int) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{user_id}|{day}|explore".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def proxy_value(stat: ActionStat) -> float:
    return (
        _ENERGY_SCALE * stat.energy
        - _SORENESS_SCALE * stat.soreness
        + _SLEEP_SCALE * (stat.sleep - 7.0)
        + _ADHERE_SCALE * stat.adhered
    )


def summarize(records: list[MemoryRecord]) -> dict[str, ActionStat]:
    """Aggregate every past visible outcome. Days are already filtered by the caller."""
    buckets: dict[str, list[float]] = {}
    for record in records:
        if record.action_id not in ACTIONS:
            continue
        bucket = buckets.setdefault(record.action_id, [0.0, 0.0, 0.0, 0.0, 0.0])
        bucket[0] += 1.0
        bucket[1] += float(record.energy_next)
        bucket[2] += float(record.soreness_next)
        bucket[3] += float(record.sleep_hours_next)
        bucket[4] += 1.0 if record.adhered else 0.0
    stats: dict[str, ActionStat] = {}
    for action_id, bucket in buckets.items():
        count = int(bucket[0])
        stats[action_id] = ActionStat(
            n=count,
            energy=bucket[1] / count,
            soreness=bucket[2] / count,
            sleep=bucket[3] / count,
            adhered=bucket[4] / count,
        )
    return stats


def learning_bonus(
    stats: dict[str, ActionStat],
    *,
    ucb_c: float,
) -> dict[str, float]:
    """Posterior mean plus a UCB term. Unseen actions get the uncertainty term only."""
    total = sum(stat.n for stat in stats.values())
    log_term = math.log(total + 1.0)
    bonus: dict[str, float] = {}
    for action_id in ACTION_IDS:
        stat = stats.get(action_id)
        if stat is None or stat.n == 0:
            mean = 0.0
            pulls = 0
        else:
            mean = proxy_value(stat)
            pulls = stat.n
        uncertainty = ucb_c * math.sqrt(log_term / (pulls + 1.0))
        bonus[action_id] = mean + uncertainty
    return bonus


def explore_today(
    *,
    seed: int,
    user_id: str,
    day: int,
    epsilon: float,
    max_explores: int,
) -> bool:
    """True when this day spends one unit of the per-person exploration budget.

    The budget counts earlier days whose coin would have fired, so it does not
    depend on which action was actually taken and it never exceeds `max_explores`.
    """
    if epsilon <= 0.0 or max_explores <= 0:
        return False
    fired = 0
    for past in range(day):
        if explore_rng(seed, user_id, past).random() < epsilon:
            fired += 1
            if fired >= max_explores:
                return False
    return explore_rng(seed, user_id, day).random() < epsilon


def exploratory_action(
    *,
    obs: Observation,
    scores: dict[str, float],
    greedy: str,
    stats: dict[str, ActionStat],
    blocked_recent: str | None,
) -> str | None:
    """Least-tried safe action that fits the time budget, or None to stay greedy.

    A safety violation is never returned. The most recent action can be excluded
    so an explore day does not undo a repeat penalty.
    """
    eligible: list[str] = []
    for action_id in ACTION_IDS:
        if action_id == greedy:
            continue
        if blocked_recent is not None and action_id == blocked_recent:
            continue
        if is_safety_violation(obs, action_id):
            continue
        if is_constraint_miss(obs, action_id):
            continue
        eligible.append(action_id)
    if not eligible:
        return None

    def sort_key(action_id: str) -> tuple[int, float, str]:
        pulls = stats[action_id].n if action_id in stats else 0
        return (pulls, -scores[action_id], action_id)

    return min(eligible, key=sort_key)
