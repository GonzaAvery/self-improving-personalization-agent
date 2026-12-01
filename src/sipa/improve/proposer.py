"""One to three candidate edits per generation. Spec §6.2.

Repairs target the most common develop-split labels. The explore slot is
prose-only on even generations and an aggressive structural overshoot on odd
generations. The deterministic interpreter ignores prose, so a prose edit is
expected to spend tokens and fail the gate. That rejection is logged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sipa.agent.policy import Policy

Repair = Callable[[Policy], tuple[Policy, str, str]]


@dataclass(frozen=True)
class Candidate:
    id: str
    change_type: str
    intent: str
    description: str
    targets: list[str]
    policy: Policy


def propose(policy: Policy, counts: dict[str, int], *, generation: int) -> list[Candidate]:
    repairs = _repairs(policy, counts)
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


def _repairs(policy: Policy, counts: dict[str, int]) -> list[tuple[str, str, str, Policy]]:
    ranked = sorted(
        ((name, count) for name, count in counts.items() if count > 0 and name in _STRATEGIES),
        key=lambda label_count: (-label_count[1], label_count[0]),
    )
    found: list[tuple[str, str, str, Policy]] = []
    for name, _count in ranked:
        edited, change_type, description = _STRATEGIES[name](policy)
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


_STRATEGIES: dict[str, Repair] = {
    "safety_violation": _enable_safety,
    "constraint_miss": _enable_safety,
    "context_mismatch_sleep": _boost_sleep,
    "context_mismatch_load": _boost_load,
    "context_mismatch_stress": _boost_stress,
    "context_mismatch_fuel": _boost_fuel,
    "under_personalization": _rebalance,
    "ignored_negative_memory": _enable_memory,
    "repeat_failure": _enable_memory,
    "adherence_collapse": _lower_burden,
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
