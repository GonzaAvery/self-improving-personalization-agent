"""Seeded population. Spec §3.1. Latent type never leaves this package via Observation."""

from __future__ import annotations

import random
from dataclasses import dataclass

from sipa.simulator.outcome import TASTE_FAMILIES, TYPE_IDS, Latent, stream_rng

# Probabilities sum to 1. Order is the draw order.
TYPE_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("sleep_limited", 0.22),
    ("underfueled", 0.16),
    ("overtrained", 0.18),
    ("stress_dominant", 0.18),
    ("sedentary_reentry", 0.14),
    ("steady", 0.12),
)

SETPOINTS: dict[str, Latent] = {
    "sleep_limited": Latent(1.70, 0.78, 0.80, 0.30, 3.0, 0.70),
    "underfueled": Latent(0.50, 0.34, 0.80, 0.28, 3.0, 0.70),
    "overtrained": Latent(0.70, 0.70, 1.85, 0.36, 5.6, 0.95),
    "stress_dominant": Latent(0.55, 0.74, 0.75, 0.70, 3.0, 0.68),
    "sedentary_reentry": Latent(0.40, 0.75, 0.35, 0.30, 2.2, 0.28),
    "steady": Latent(0.40, 0.78, 0.72, 0.26, 2.2, 0.88),
}

# Goals are visible and must not contain a latent type id. Spec §3.1.
GOALS: dict[str, tuple[str, ...]] = {
    "sleep_limited": (
        "Finish a 10K this spring",
        "Stay consistent this month",
        "Feel faster on easy days",
    ),
    "underfueled": ("Build some strength", "Train after work", "Drop a little weight"),
    "overtrained": ("Get through the training block", "Race in six weeks", "Keep my streak"),
    "stress_dominant": (
        "Sleep better on weeknights",
        "Have energy for my kids",
        "Train without dreading it",
    ),
    "sedentary_reentry": ("Start moving again", "Walk most days", "Be less stiff"),
    "steady": (
        "Hold my current fitness",
        "Stay healthy through the season",
        "Train five days without crashing",
    ),
}

TIME_BUDGETS: tuple[int, ...] = (20, 30, 45, 60)
TIME_BUDGET_WEIGHTS: tuple[float, ...] = (0.20, 0.35, 0.30, 0.15)


def draw_type(rng: random.Random) -> str:
    roll = rng.random()
    cursor = 0.0
    for name, weight in TYPE_WEIGHTS:
        cursor += weight
        if roll <= cursor:
            return name
    return TYPE_IDS[-1]


@dataclass(frozen=True)
class User:
    id: str
    index: int
    latent_type: str
    adherence_trait: float
    injury: bool
    time_budget_min: int
    goal: str
    setpoint: Latent
    latent0: Latent
    taste_family: str


def build_users(n_users: int, seed: int) -> list[User]:
    """Population is a pure function of `(n_users, seed)`."""
    if n_users < 1:
        raise ValueError("n_users must be positive")
    rng = random.Random(seed)
    users: list[User] = []
    for index in range(n_users):
        latent_type = draw_type(rng)
        setpoint = SETPOINTS[latent_type].copy()
        # Separate stream so taste does not reshuffle type, injury, or goal.
        taste_draw = stream_rng(seed, index, 0, "taste").randrange(len(TASTE_FAMILIES))
        taste_family = TASTE_FAMILIES[taste_draw]
        users.append(
            User(
                id=f"u{index:04d}",
                index=index,
                latent_type=latent_type,
                adherence_trait=rng.uniform(0.62, 0.90),
                injury=rng.random() < 0.12,
                time_budget_min=rng.choices(TIME_BUDGETS, weights=TIME_BUDGET_WEIGHTS, k=1)[0],
                goal=rng.choice(GOALS[latent_type]),
                setpoint=setpoint,
                latent0=setpoint.copy(),
                taste_family=taste_family,
            )
        )
    return users
