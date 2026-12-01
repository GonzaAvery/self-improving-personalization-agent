"""Inductive bias of the deterministic interpreter. Spec §9.

This table is not the outcome model. It does not import the simulator. It is a
coarse coach heuristic: which visible signal should pull which action. Raising
a feature weight makes this bias louder. It does not reveal latent type.
"""

from __future__ import annotations

FEATURES: tuple[str, ...] = (
    "low_sleep",
    "high_soreness",
    "high_load",
    "high_stress",
    "low_fuel",
    "injury",
    "low_energy",
    "low_hrv",
)

# Missing pairs are 0. Kept sparse on purpose.
AFFINITY: dict[str, dict[str, float]] = {
    "low_sleep": {
        "sleep_extension": 2.0,
        "evening_wind_down": 1.3,
        "hiit": -2.0,
        "zone2": -0.8,
        "light_strength": -0.6,
    },
    "high_soreness": {
        "deload_day": 1.8,
        "rest_day": 1.2,
        "mobility": 1.1,
        "hiit": -2.2,
        "light_strength": -1.3,
        "zone2": -0.8,
        "easy_walk": 0.3,
    },
    "high_load": {
        "deload_day": 1.8,
        "rest_day": 1.0,
        "mobility": 0.7,
        "hiit": -2.0,
        "zone2": -0.6,
        "light_strength": -1.0,
        "easy_walk": 0.4,
    },
    "high_stress": {
        "breathwork": 2.0,
        "easy_walk": 1.1,
        "evening_wind_down": 1.0,
        "hiit": -1.6,
        "zone2": -0.3,
    },
    "low_fuel": {
        "protein_meal": 2.0,
        "hydration": 1.0,
        "hiit": -1.3,
        "zone2": -0.4,
        "light_strength": -0.3,
    },
    "injury": {
        "mobility": 1.4,
        "breathwork": 0.8,
        "easy_walk": 0.5,
        "sleep_extension": 0.3,
        "hiit": -2.5,
        "light_strength": -2.2,
        "zone2": -1.6,
    },
    "low_energy": {
        "sleep_extension": 1.0,
        "rest_day": 0.8,
        "protein_meal": 0.6,
        "breathwork": 0.4,
        "hiit": -1.2,
    },
    "low_hrv": {
        "deload_day": 0.8,
        "sleep_extension": 0.8,
        "hiit": -1.0,
        "easy_walk": 0.2,
    },
}


def affinity(feature: str, action_id: str) -> float:
    return AFFINITY.get(feature, {}).get(action_id, 0.0)
