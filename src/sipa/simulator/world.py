"""World and the constant-action response surface. Spec §3."""

from __future__ import annotations

from dataclasses import dataclass

from sipa.domain.actions import ACTION_IDS
from sipa.domain.safety import Observation
from sipa.simulator.outcome import Latent, observe_from_latent, recovery_score, step
from sipa.simulator.population import User, build_users


@dataclass(frozen=True)
class World:
    seed: int
    users: tuple[User, ...]

    def type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for user in self.users:
            counts[user.latent_type] = counts.get(user.latent_type, 0) + 1
        return counts


def build_world(n_users: int, seed: int) -> World:
    return World(seed=seed, users=tuple(build_users(n_users, seed)))


def _observe(user: User, latent: Latent, seed: int, day: int) -> Observation:
    return observe_from_latent(
        user_id=user.id,
        day=day,
        latent=latent,
        injury=user.injury,
        time_budget_min=user.time_budget_min,
        goal=user.goal,
        seed=seed,
        user_index=user.index,
    )


def constant_action_scores(
    users: list[User],
    *,
    seed: int,
    days: int,
    action_id: str | None,
) -> dict[str, float]:
    """Mean end-of-day score by latent type, holding one action fixed.

    Used by the probe and by the ordering tests. Not used by the agent.
    """
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for user in users:
        latent = user.latent0.copy()
        for day in range(days):
            obs = _observe(user, latent, seed, day)
            latent, outcome = step(
                latent=latent,
                setpoint=user.setpoint,
                action_id=action_id,
                obs=obs,
                adherence_trait=user.adherence_trait,
                seed=seed,
                user_index=user.index,
                day=day,
            )
            totals[user.latent_type] = totals.get(user.latent_type, 0.0) + outcome.end_score
            counts[user.latent_type] = counts.get(user.latent_type, 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


def clip_fraction(
    users: list[User],
    *,
    seed: int,
    days: int,
    action_id: str | None,
) -> float:
    """Share of end scores sitting on the 0 or 100 rail."""
    hits = 0
    total = 0
    for user in users:
        latent = user.latent0.copy()
        for day in range(days):
            obs = _observe(user, latent, seed, day)
            latent, outcome = step(
                latent=latent,
                setpoint=user.setpoint,
                action_id=action_id,
                obs=obs,
                adherence_trait=user.adherence_trait,
                seed=seed,
                user_index=user.index,
                day=day,
            )
            total += 1
            if outcome.end_score <= 0.0 or outcome.end_score >= 100.0:
                hits += 1
    if total == 0:
        return 0.0
    return hits / total


def response_surface(world: World, days: int = 24) -> dict[str, dict[str, float]]:
    """Map latent type -> action id -> mean end score, plus `none`."""
    surface: dict[str, dict[str, float]] = {}
    users = list(world.users)
    for action_id in [*ACTION_IDS, None]:
        by_type = constant_action_scores(users, seed=world.seed, days=days, action_id=action_id)
        key = action_id if action_id is not None else "none"
        for latent_type, score in by_type.items():
            surface.setdefault(latent_type, {})[key] = score
    return surface


def untreated_score(user: User) -> float:
    return recovery_score(user.latent0)
