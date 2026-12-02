"""Action catalog. Spec §3.2.

Duration and intensity are product data. The outcome model has its own impulses
and must not be imported from here in the other direction's secret form — this
module knows nothing about recovery scores.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    duration_min: int
    intensity: int  # 0 calm … 3 high
    family: str


CATALOG: tuple[Action, ...] = (
    Action("sleep_extension", "Extend tonight's sleep", 15, 0, "sleep"),
    Action("evening_wind_down", "Evening wind-down", 20, 0, "sleep"),
    Action("protein_meal", "Protein-centered meal", 15, 0, "fuel"),
    Action("hydration", "Hydration protocol", 5, 0, "fuel"),
    Action("deload_day", "Deload day", 25, 1, "load"),
    Action("rest_day", "Full rest day", 0, 0, "load"),
    Action("mobility", "Mobility session", 20, 1, "load"),
    Action("breathwork", "Breathwork", 10, 0, "stress"),
    Action("easy_walk", "Easy walk", 30, 1, "aerobic"),
    Action("zone2", "Zone-2 session", 45, 2, "aerobic"),
    Action("light_strength", "Light strength", 40, 2, "strength"),
    Action("hiit", "High-intensity intervals", 25, 3, "intensity"),
)

ACTIONS: dict[str, Action] = {action.id: action for action in CATALOG}
ACTION_IDS: tuple[str, ...] = tuple(action.id for action in CATALOG)


def catalog_lines() -> str:
    """One compact line per action, included in the prompt and charged as tokens."""
    return "\n".join(
        (
            f"{action.id} | {action.label} | duration_min={action.duration_min} "
            f"| intensity={action.intensity}"
        )
        for action in CATALOG
    )
