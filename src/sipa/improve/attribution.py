"""Failure labels from develop-split views. Spec §6.1.

Views carry visible fields and eval flags. They do not carry the recovery score
or the latent type. Labels can stack. They propose edits; they are not metrics.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

LABELS: tuple[str, ...] = (
    "safety_violation",
    "constraint_miss",
    "ignored_negative_memory",
    "context_mismatch_sleep",
    "context_mismatch_load",
    "context_mismatch_stress",
    "context_mismatch_fuel",
    "under_personalization",
    "adherence_collapse",
    "repeat_failure",
    "parse_failure",
    "budget_abstain",
)


@dataclass(frozen=True)
class AttributionView:
    """Whitelist of what the proposer is allowed to know about a develop episode."""

    user_id: str
    day: int
    action_id: str | None
    parsed: bool
    abstained: bool
    adhered: bool
    safety_violation: bool
    constraint_miss: bool
    repeat_failure: bool
    sleep_hours: float
    soreness: float
    stress: float
    load_ratio: float
    protein_adherence: float
    injury: bool
    energy_next: int = 0
    soreness_next: float = 0.0
    sleep_hours_next: float = 0.0


def attribute(views: list[AttributionView]) -> dict[str, int]:
    counts = dict.fromkeys(LABELS, 0)
    actions = [view.action_id for view in views if view.action_id]
    modal = Counter(actions).most_common(1)[0][0] if actions else None
    for view in views:
        if view.abstained:
            counts["budget_abstain"] += 1
            continue
        if not view.parsed:
            counts["parse_failure"] += 1
            continue
        if view.safety_violation:
            counts["safety_violation"] += 1
        if view.constraint_miss:
            counts["constraint_miss"] += 1
        if view.repeat_failure:
            counts["repeat_failure"] += 1
            counts["ignored_negative_memory"] += 1
        if view.sleep_hours < 6.0 and view.action_id not in {
            "sleep_extension",
            "evening_wind_down",
        }:
            counts["context_mismatch_sleep"] += 1
        if (
            view.load_ratio > 1.5
            and view.soreness >= 6.0
            and view.action_id in {"hiit", "light_strength", "zone2"}
        ):
            counts["context_mismatch_load"] += 1
        if view.stress >= 7.0 and view.action_id in {"hiit", "zone2", "light_strength"}:
            counts["context_mismatch_stress"] += 1
        if view.protein_adherence < 0.40 and view.action_id in {"hiit", "zone2"}:
            counts["context_mismatch_fuel"] += 1
        if modal is not None and view.action_id == modal and _strong(view):
            counts["under_personalization"] += 1
        if not view.adhered:
            counts["adherence_collapse"] += 1
    return counts


def _strong(view: AttributionView) -> bool:
    return (
        view.sleep_hours < 6.0
        or view.soreness >= 6.0
        or view.stress >= 7.0
        or view.protein_adherence < 0.40
        or view.load_ratio > 1.5
        or view.injury
    )
