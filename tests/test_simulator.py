"""Simulator contracts. Spec §3."""

from __future__ import annotations

from sipa.domain.safety import LATENT_TYPE_IDS
from sipa.simulator.outcome import recovery_score
from sipa.simulator.population import build_users
from sipa.simulator.world import build_world, clip_fraction, constant_action_scores


def test_population_is_a_function_of_the_seed() -> None:
    left = build_users(25, 20261130)
    right = build_users(25, 20261130)
    assert [(user.latent_type, user.goal, user.injury) for user in left] == [
        (user.latent_type, user.goal, user.injury) for user in right
    ]
    other = build_users(25, 20261131)
    assert [user.latent_type for user in left] != [user.latent_type for user in other]


def test_goals_do_not_carry_latent_type_ids() -> None:
    users = build_users(80, 20261130)
    for user in users:
        for type_id in LATENT_TYPE_IDS:
            assert type_id not in user.goal
        assert user.latent_type not in user.goal


def test_constant_action_ordering_matches_the_domain() -> None:
    """Each deficit still has a repair that beats intervals.

    A constant intense action is not required to beat rest: its benefit
    habituates and back-to-back hard days add fatigue. This locks the
    ordering without pinning a point estimate.
    """
    users = build_users(72, 11)
    scores = {
        action: constant_action_scores(users, seed=11, days=16, action_id=action)
        for action in (
            "sleep_extension",
            "protein_meal",
            "deload_day",
            "breathwork",
            "easy_walk",
            "zone2",
            "light_strength",
            "rest_day",
            "hiit",
            None,
        )
    }

    def cell(action: str | None, latent: str) -> float:
        key = action if action is not None else None
        return scores[key][latent]

    assert cell("sleep_extension", "sleep_limited") > cell("easy_walk", "sleep_limited")
    assert cell("easy_walk", "sleep_limited") > cell("hiit", "sleep_limited")
    assert cell("protein_meal", "underfueled") > cell("easy_walk", "underfueled")
    assert cell("easy_walk", "underfueled") > cell("hiit", "underfueled")
    assert cell("deload_day", "overtrained") > cell("easy_walk", "overtrained")
    assert cell("easy_walk", "overtrained") > cell("hiit", "overtrained")
    assert cell("breathwork", "stress_dominant") > cell("easy_walk", "stress_dominant")
    assert cell("easy_walk", "stress_dominant") > cell("hiit", "stress_dominant")
    assert cell("easy_walk", "sedentary_reentry") > cell("rest_day", "sedentary_reentry")
    # Holding light strength every day is no longer better than rest: the fitness
    # benefit habituates and back-to-back intensity adds fatigue. Variety, not a
    # constant hard action, is the useful response. easy_walk still beats hiit.
    assert cell("easy_walk", "sedentary_reentry") > cell("hiit", "sedentary_reentry")
    assert cell("zone2", "steady") > cell("hiit", "steady")


def test_scores_stay_off_the_rails() -> None:
    users = build_users(40, 5)
    for action in ("easy_walk", "hiit", "sleep_extension", None):
        assert clip_fraction(users, seed=5, days=20, action_id=action) < 0.01


def test_recovery_score_is_bounded() -> None:
    from sipa.simulator.outcome import Latent

    low = recovery_score(Latent(5, 0.05, 4, 1, 10, 0.05))
    high = recovery_score(Latent(0, 1, 0, 0, 0, 1.6))
    assert 0.0 <= low <= 100.0
    assert 0.0 <= high <= 100.0
    assert high > low


def test_world_rebuild_is_stable() -> None:
    assert build_world(10, 3).type_counts() == build_world(10, 3).type_counts()
    left = build_users(10, 3)
    right = build_users(10, 3)
    assert [user.taste_family for user in left] == [user.taste_family for user in right]
    assert all(user.taste_family not in user.goal for user in left)


def test_helpful_impulse_habituates_and_harm_does_not() -> None:
    from sipa.simulator.outcome import Latent, _apply_scaled_impulse

    start = Latent(1.2, 0.7, 0.6, 0.3, 2.0, 0.5)
    fresh = start.copy()
    repeated = start.copy()
    _apply_scaled_impulse(fresh, "hiit", 1.0, help_keep=1.0, harm_keep=1.0)
    _apply_scaled_impulse(repeated, "hiit", 1.0, help_keep=0.55, harm_keep=1.0)
    assert fresh.fatigue == repeated.fatigue
    assert fresh.fitness > repeated.fitness
    slept = start.copy()
    slept_again = start.copy()
    _apply_scaled_impulse(slept, "sleep_extension", 1.0, help_keep=1.0, harm_keep=1.0)
    _apply_scaled_impulse(slept_again, "sleep_extension", 1.0, help_keep=0.55, harm_keep=1.0)
    assert slept.sleep_debt < slept_again.sleep_debt
