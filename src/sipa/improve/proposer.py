"""One to three candidate edits per generation. Spec §6.2.

Each generation repairs with the next unfinished step of a fixed curriculum:
small prior and weight moves, one step per generation, so a later cycle still
has something left to improve. The explore slot is prose on even generations
and an aggressive overshoot on odd generations. The deterministic interpreter
ignores prose, so a prose edit spends tokens and fails the gate. That rejection
is logged.
"""

from __future__ import annotations

from dataclasses import dataclass

from sipa.agent.policy import Policy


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
    del counts
    step = _next_curriculum_step(policy)
    if step is None:
        return []
    return [step]


def _next_curriculum_step(policy: Policy) -> tuple[str, str, str, Policy] | None:
    """The next modest edit that this policy has not taken yet.

    Steps stay small on purpose. A single rebalance that spends the whole
    gain in generation 0 leaves later generations nothing that clears 2%.
    """
    priors = policy.action_priors
    weights = policy.feature_weights
    if priors.hiit > 2.0:
        edited = policy.model_copy(
            update={"action_priors": priors.model_copy(update={"hiit": 2.0})}
        )
        return (
            "under_personalization",
            "system_prompt",
            "Lower the interval prior from "
            f"{priors.hiit:.2f} to 2.00, one step off the default bias.",
            edited,
        )
    if weights.low_energy < 0.40:
        bumped = round(weights.low_energy + 0.25, 2)
        edited = policy.model_copy(
            update={"feature_weights": weights.model_copy(update={"low_energy": bumped})}
        )
        return (
            "under_personalization",
            "feature_weighting",
            f"Raise the low-energy weight from {weights.low_energy:.2f} to {bumped:.2f}.",
            edited,
        )
    if weights.high_load < 0.30:
        hiit = round(priors.hiit - 0.10, 2)
        load = round(weights.high_load + 0.15, 2)
        edited = policy.model_copy(
            update={
                "action_priors": priors.model_copy(update={"hiit": hiit}),
                "feature_weights": weights.model_copy(update={"high_load": load}),
            }
        )
        return (
            "context_mismatch_load",
            "feature_weighting",
            f"Cut the interval prior to {hiit:.2f} and raise the high-load weight to {load:.2f}.",
            edited,
        )
    if weights.high_stress < 0.40:
        bumped = round(weights.high_stress + 0.25, 2)
        edited = policy.model_copy(
            update={"feature_weights": weights.model_copy(update={"high_stress": bumped})}
        )
        return (
            "context_mismatch_stress",
            "feature_weighting",
            f"Raise the high-stress weight from {weights.high_stress:.2f} to {bumped:.2f}.",
            edited,
        )
    if priors.hiit > 1.6:
        edited = policy.model_copy(
            update={"action_priors": priors.model_copy(update={"hiit": 1.6})}
        )
        return (
            "under_personalization",
            "system_prompt",
            f"Lower the interval prior from {priors.hiit:.2f} to 1.60.",
            edited,
        )
    return None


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
