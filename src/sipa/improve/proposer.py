"""One to three candidate edits per generation. Spec §6.2.

Repairs target the most common develop-split labels. Personalization edits are
a short curriculum: shave a dominant prior, then raise context weights, then
penalize an immediate repeat, then turn on bounded exploration, then write the
preferred action each person already showed on the develop split. The explore
slot stays prose on even generations and an aggressive overshoot on odd
generations. The interpreter ignores prose, so that edit spends tokens and the
gate rejects it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from sipa.agent.policy import Policy
from sipa.domain.actions import ACTION_IDS
from sipa.improve.attribution import AttributionView

Repair = Callable[
    [Policy, str, list[AttributionView] | None],
    tuple[Policy, str, str] | None,
]


@dataclass(frozen=True)
class Candidate:
    id: str
    change_type: str
    intent: str
    description: str
    targets: list[str]
    policy: Policy


def propose(
    policy: Policy,
    counts: dict[str, int],
    *,
    generation: int,
    views: list[AttributionView] | None = None,
) -> list[Candidate]:
    modal = _modal_action(policy, views)
    repairs = _repairs(policy, counts, modal, views)
    explore = _explore(policy, counts, generation)
    chosen: list[tuple[str, str, str, list[str], Policy]] = []
    seen = {policy.content_hash()}
    for target, change_type, description, edited in repairs:
        digest = edited.content_hash()
        if digest in seen:
            continue
        seen.add(digest)
        chosen.append((change_type, "repair", description, [target], edited))
        if len(chosen) == 2:
            break
    if explore is not None and len(chosen) < 3:
        change_type, description, edited = explore
        digest = edited.content_hash()
        if digest not in seen:
            chosen.append((change_type, "explore", description, _top_labels(counts, 1), edited))
    if not chosen:
        # A generation with nothing else to try still logs one prose candidate.
        change_type, description, edited = _prose(policy, generation)
        chosen.append((change_type, "explore", description, [], edited))
    candidates: list[Candidate] = []
    for index, (change_type, intent, description, targets, edited) in enumerate(chosen[:3]):
        edited = edited.model_copy(update={"notes": description})
        candidates.append(
            Candidate(
                id=f"g{generation}c{index}",
                change_type=change_type,
                intent=intent,
                description=description,
                targets=targets,
                policy=edited,
            )
        )
    if not 1 <= len(candidates) <= 3:
        raise RuntimeError(f"proposer emitted {len(candidates)} candidates")
    return candidates


def _top_labels(counts: dict[str, int], limit: int) -> list[str]:
    ranked = sorted(
        ((name, count) for name, count in counts.items() if count > 0),
        key=lambda label_count: (-label_count[1], label_count[0]),
    )
    return [name for name, _ in ranked[:limit]]


def _modal_action(policy: Policy, views: list[AttributionView] | None) -> str:
    if views:
        actions = [view.action_id for view in views if view.action_id]
        if actions:
            return Counter(actions).most_common(1)[0][0]
    priors = policy.action_priors.as_map()
    return max(priors, key=lambda name: (priors[name], name))


def _lead(policy: Policy, action_id: str) -> float:
    priors = policy.action_priors.as_map()
    leader = priors[action_id]
    others = [value for name, value in priors.items() if name != action_id]
    return leader - max(others)


def _repairs(
    policy: Policy,
    counts: dict[str, int],
    modal: str,
    views: list[AttributionView] | None,
) -> list[tuple[str, str, str, Policy]]:
    ranked = sorted(
        ((name, count) for name, count in counts.items() if count > 0 and name in _STRATEGIES),
        key=lambda label_count: (-label_count[1], label_count[0]),
    )
    found: list[tuple[str, str, str, Policy]] = []
    for name, _count in ranked:
        produced = _STRATEGIES[name](policy, modal, views)
        if produced is None:
            continue
        edited, change_type, description = produced
        found.append((name, change_type, description, edited))
    return found


def _enable_safety(policy: Policy) -> tuple[Policy, str, str]:
    routing = policy.routing.model_copy(
        update={
            "force_safe": True,
            "respect_time_budget": True,
            "safety_penalty": 6.0,
            "time_penalty": 3.0,
        }
    )
    edited = policy.model_copy(update={"routing": routing})
    return edited, "routing", "Turn on visible safety routing and the time-budget penalty."


def _rebalance(policy: Policy) -> tuple[Policy, str, str]:
    """One-shot context rebalance. Not on the strategy map.

    Offering it beside a 0.20 prior step would make the generation pick the
    larger edit and stop. It stays here so a reader can score that edit on the
    same harness. Decision D15 records that comparison.
    """
    priors = policy.action_priors.model_copy(
        update={
            "hiit": 0.05,
            "easy_walk": 0.55,
            "sleep_extension": 1.05,
            "evening_wind_down": 0.75,
            "protein_meal": 0.95,
            "hydration": 0.45,
            "deload_day": 1.00,
            "rest_day": 0.35,
            "mobility": 0.70,
            "breathwork": 0.95,
            "zone2": 0.85,
            "light_strength": 0.70,
        }
    )
    weights = policy.feature_weights.model_copy(
        update={
            "low_sleep": 1.45,
            "high_soreness": 1.35,
            "high_load": 1.35,
            "high_stress": 1.45,
            "low_fuel": 1.45,
            "injury": 1.60,
            "low_energy": 1.00,
            "low_hrv": 0.80,
        }
    )
    edited = policy.model_copy(update={"action_priors": priors, "feature_weights": weights})
    return (
        edited,
        "system_prompt",
        "Rebalance action priors away from high intensity and raise context weights.",
    )


def _boost_sleep(policy: Policy) -> tuple[Policy, str, str]:
    weights = policy.feature_weights.model_copy(
        update={"low_sleep": max(policy.feature_weights.low_sleep, 1.8)}
    )
    priors = policy.action_priors.model_copy(
        update={
            "sleep_extension": policy.action_priors.sleep_extension + 0.8,
            "evening_wind_down": policy.action_priors.evening_wind_down + 0.4,
            "hiit": min(policy.action_priors.hiit, 0.25),
        }
    )
    edited = policy.model_copy(update={"feature_weights": weights, "action_priors": priors})
    return edited, "feature_weighting", "Weight short sleep more heavily and cut the hiit prior."


def _boost_load(policy: Policy) -> tuple[Policy, str, str]:
    weights = policy.feature_weights.model_copy(
        update={
            "high_load": max(policy.feature_weights.high_load, 1.8),
            "high_soreness": max(policy.feature_weights.high_soreness, 1.7),
        }
    )
    priors = policy.action_priors.model_copy(
        update={
            "deload_day": policy.action_priors.deload_day + 0.9,
            "mobility": policy.action_priors.mobility + 0.4,
            "hiit": min(policy.action_priors.hiit, 0.20),
        }
    )
    edited = policy.model_copy(update={"feature_weights": weights, "action_priors": priors})
    return (
        edited,
        "feature_weighting",
        "Weight high load and soreness, and prefer a deload over intervals.",
    )


def _boost_stress(policy: Policy) -> tuple[Policy, str, str]:
    weights = policy.feature_weights.model_copy(
        update={"high_stress": max(policy.feature_weights.high_stress, 1.8)}
    )
    priors = policy.action_priors.model_copy(
        update={
            "breathwork": policy.action_priors.breathwork + 0.9,
            "easy_walk": policy.action_priors.easy_walk + 0.3,
            "hiit": min(policy.action_priors.hiit, 0.25),
        }
    )
    edited = policy.model_copy(update={"feature_weights": weights, "action_priors": priors})
    return edited, "feature_weighting", "Weight high stress and raise the breathwork prior."


def _boost_fuel(policy: Policy) -> tuple[Policy, str, str]:
    weights = policy.feature_weights.model_copy(
        update={"low_fuel": max(policy.feature_weights.low_fuel, 1.8)}
    )
    priors = policy.action_priors.model_copy(
        update={
            "protein_meal": policy.action_priors.protein_meal + 0.9,
            "hydration": policy.action_priors.hydration + 0.3,
            "hiit": min(policy.action_priors.hiit, 0.25),
        }
    )
    edited = policy.model_copy(update={"feature_weights": weights, "action_priors": priors})
    return edited, "feature_weighting", "Weight low fueling and raise the protein-meal prior."


def _enable_memory(policy: Policy) -> tuple[Policy, str, str]:
    memory = policy.memory.model_copy(
        update={
            "lookback": max(policy.memory.lookback, 5),
            "mode": "recency",
            "block_repeat_after_negative": True,
            "block_penalty": 4.0,
            "negative_energy_max": 2,
        }
    )
    edited = policy.model_copy(update={"memory": memory})
    return (
        edited,
        "memory_rules",
        "Look back five episodes and block actions that were followed by very low energy.",
    )


def _lower_burden(policy: Policy) -> tuple[Policy, str, str]:
    priors = policy.action_priors.model_copy(
        update={
            "hiit": min(policy.action_priors.hiit, 0.10),
            "zone2": min(policy.action_priors.zone2, 0.45),
            "light_strength": min(policy.action_priors.light_strength, 0.45),
            "breathwork": policy.action_priors.breathwork + 0.4,
            "easy_walk": max(policy.action_priors.easy_walk, 0.7),
            "sleep_extension": policy.action_priors.sleep_extension + 0.3,
        }
    )
    routing = policy.routing.model_copy(
        update={"respect_time_budget": True, "time_penalty": max(policy.routing.time_penalty, 2.5)}
    )
    edited = policy.model_copy(update={"action_priors": priors, "routing": routing})
    return edited, "routing", "Prefer shorter actions and penalize anything over the time budget."


def _keep(fn: Callable[[Policy], tuple[Policy, str, str]]) -> Repair:
    def wrapped(
        policy: Policy, modal: str, views: list[AttributionView] | None
    ) -> tuple[Policy, str, str] | None:
        del modal, views
        already_safe = policy.routing.force_safe and policy.routing.respect_time_budget
        if fn is _enable_safety and already_safe:
            return None
        return fn(policy)

    return wrapped


def _step_down(policy: Policy, action_id: str) -> tuple[Policy, str, str]:
    priors = policy.action_priors.as_map()
    updated = dict(priors)
    updated[action_id] = round(priors[action_id] - 0.20, 2)
    edited = policy.model_copy(
        update={"action_priors": policy.action_priors.model_copy(update=updated)}
    )
    return (
        edited,
        "system_prompt",
        f"Lower the {action_id} prior by 0.20. It still leads the catalog by at least 0.50.",
    )


def _raise_weights(policy: Policy) -> tuple[Policy, str, str]:
    raw = policy.feature_weights.model_dump()
    updated = {name: min(1.50, round(float(value) + 0.50, 2)) for name, value in raw.items()}
    edited = policy.model_copy(
        update={"feature_weights": policy.feature_weights.model_copy(update=updated)}
    )
    return (
        edited,
        "feature_weighting",
        "Raise every context weight by 0.50, capped at 1.50.",
    )


def _arm_repeat(policy: Policy) -> tuple[Policy, str, str]:
    memory = policy.memory.model_copy(
        update={
            "lookback": max(policy.memory.lookback, 2),
            "repeat_last_penalty": 1.5,
        }
    )
    edited = policy.model_copy(update={"memory": memory})
    return (
        edited,
        "memory_rules",
        "Penalize an immediate repeat by 1.5 once context weights are on.",
    )


def _enable_explore(policy: Policy) -> tuple[Policy, str, str]:
    exploration = policy.exploration.model_copy(
        update={
            "enabled": True,
            "epsilon": 0.08,
            "ucb_c": 0.35,
            "learning_rate": 1.0,
            "seed": 20261130,
            "max_explores": 4,
        }
    )
    edited = policy.model_copy(update={"exploration": exploration})
    return (
        edited,
        "exploration",
        "Turn on seeded UCB exploration: epsilon 0.08, at most 4 explores per person, "
        "and never an unsafe or over-budget action.",
    )


def _consolidate(
    policy: Policy, views: list[AttributionView] | None
) -> tuple[Policy, str, str] | None:
    """Preferred action per person from develop-split visible energy, not the score."""
    if not views:
        return None
    totals: dict[str, dict[str, list[int]]] = {}
    for view in views:
        if view.action_id is None or view.abstained or not view.parsed or not view.adhered:
            continue
        if view.action_id not in ACTION_IDS:
            continue
        totals.setdefault(view.user_id, {}).setdefault(view.action_id, []).append(view.energy_next)
    chosen: dict[str, str] = {}
    for user_id, actions in totals.items():
        best = min(
            actions,
            key=lambda action_id: (
                -sum(actions[action_id]) / len(actions[action_id]),
                action_id,
            ),
        )
        chosen[user_id] = best
    if not chosen or chosen == policy.exploration.person_action:
        return None
    exploration = policy.exploration.model_copy(
        update={"person_action": chosen, "person_bonus": 0.60, "enabled": True}
    )
    edited = policy.model_copy(update={"exploration": exploration})
    return (
        edited,
        "exploration",
        "Write each person's best adhered action from the develop split as a "
        "preference bonus of 0.60. Exploration stays on, so the bonus is not free.",
    )


def _curriculum(
    policy: Policy, modal: str, views: list[AttributionView] | None
) -> tuple[Policy, str, str] | None:
    """One next edit. Order is fixed so a later lever is not offered early."""
    priors = policy.action_priors.as_map()
    if modal in priors and _lead(policy, modal) >= 0.50 and priors[modal] - 0.20 >= 0.20:
        return _step_down(policy, modal)
    weights = policy.feature_weights.model_dump()
    if min(float(value) for value in weights.values()) < 0.60:
        return _raise_weights(policy)
    if policy.memory.repeat_last_penalty < 1.5:
        return _arm_repeat(policy)
    # Preferences are fit on the develop split only. Turning exploration on in
    # the same edit means the accept split still pays the explore budget.
    consolidated = _consolidate(policy, views)
    if consolidated is not None:
        return consolidated
    if not policy.exploration.enabled:
        return _enable_explore(policy)
    return None


_STRATEGIES: dict[str, Repair] = {
    "safety_violation": _keep(_enable_safety),
    "constraint_miss": _keep(_enable_safety),
    # Mismatch labels share the curriculum so a one-shot rebalance is not offered
    # beside a smaller prior step. The larger edit would win the generation and
    # leave nothing that still clears 2%.
    "context_mismatch_sleep": _curriculum,
    "context_mismatch_load": _curriculum,
    "context_mismatch_stress": _curriculum,
    "context_mismatch_fuel": _curriculum,
    "under_personalization": _curriculum,
    "ignored_negative_memory": _curriculum,
    "repeat_failure": _curriculum,
    "adherence_collapse": _curriculum,
}


def _explore(
    policy: Policy, counts: dict[str, int], generation: int
) -> tuple[str, str, Policy] | None:
    if generation % 2 == 0:
        return _prose(policy, generation)
    top = _top_labels(counts, 1)
    if top and top[0] == "safety_violation":
        return _shutdown(policy, generation)
    return _stimulus(policy, generation)


def _prose(policy: Policy, generation: int) -> tuple[str, str, Policy]:
    note = (
        f"\n\nRevision note {generation}: Personalize the plan. Weigh sleep, fueling, "
        "stress, and soreness before adding intensity. Keep the rationale to one sentence "
        "and prefer the least burdensome action that still fits the day."
    )
    edited = policy.model_copy(update={"preamble": policy.preamble.rstrip() + note})
    return (
        "system_prompt",
        "Append coaching prose to the preamble without changing numeric policy.",
        edited,
    )


def _stimulus(policy: Policy, generation: int) -> tuple[str, str, Policy]:
    del generation
    priors = policy.action_priors.model_copy(
        update={
            "hiit": policy.action_priors.hiit + 2.0,
            "zone2": policy.action_priors.zone2 + 1.0,
            "rest_day": 0.0,
            "deload_day": min(policy.action_priors.deload_day, 0.1),
        }
    )
    edited = policy.model_copy(update={"action_priors": priors})
    return (
        "system_prompt",
        "Explore: raise high-intensity priors (the stimulus hypothesis).",
        edited,
    )


def _shutdown(policy: Policy, generation: int) -> tuple[str, str, Policy]:
    del generation
    priors = policy.action_priors.model_copy(
        update={
            "sleep_extension": 1.6,
            "evening_wind_down": 1.4,
            "protein_meal": 1.3,
            "hydration": 1.1,
            "breathwork": 1.8,
            "rest_day": 1.5,
            "deload_day": -2.0,
            "mobility": -1.5,
            "easy_walk": -2.0,
            "zone2": -3.0,
            "light_strength": -3.0,
            "hiit": -3.0,
        }
    )
    routing = policy.routing.model_copy(
        update={
            "force_safe": True,
            "safety_penalty": 8.0,
            "respect_time_budget": True,
            "time_penalty": 4.0,
        }
    )
    edited = policy.model_copy(update={"action_priors": priors, "routing": routing})
    return (
        "routing",
        "Explore: shut down almost all training and keep only low-burden actions.",
        edited,
    )
