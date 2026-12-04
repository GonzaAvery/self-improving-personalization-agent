"""Ground-truth outcome model. Spec §3.3.

Do not import this module from sipa.agent, sipa.llm, sipa.improve.attribution,
or sipa.improve.proposer. The score is nonlinear on purpose: an impulse that
repairs a component a user is not short of does little, and an impulse that
adds load on top of an existing overload does a lot.

Daily update (rate = 0.5):

    state <- (1 - rate) * state + rate * setpoint + scale * impulse(action)

with scale = 1 when the user adheres, 0.15 when they do not, and 0 when the
arm recommends nothing. The adherence coin is drawn from (seed, user, day)
and does not depend on the action id, so arms share common random numbers.

Four further effects sit on that update. The constants are round and are not
fit to the acceptance bar.

- Helpful impulse components habituate. The n-th consecutive day of the same
  action keeps ``0.55 ** n`` of each helpful component. Harmful components
  do not habituate: a second interval still costs fatigue.
- Two consecutive days at intensity 2 or more add fatigue and soreness on top
  of the action impulse.
- A skipped recommendation lowers the next hard ask's adherence probability.
- Each person has a hidden taste family, drawn from ``(seed, user, "taste")``.
  A matching action shifts stress and fitness a little; a non-matching training
  action keeps less of its fitness impulse and adds stress. Taste is not an
  observation field.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from sipa.domain.actions import ACTION_IDS, ACTIONS
from sipa.domain.safety import Observation

TYPE_IDS: tuple[str, ...] = (
    "sleep_limited",
    "underfueled",
    "overtrained",
    "stress_dominant",
    "sedentary_reentry",
    "steady",
)

MIX_RATE = 0.5
PARTIAL_ADHERENCE_SCALE = 0.15

# Helpful components of a repeated action. 0.55 ** consecutive_same.
HELP_REPEAT_DECAY = 0.55
# Harmful components do not shrink when the same action is repeated.
HARM_REPEAT_DECAY = 1.0
INTENSE_STACK_FATIGUE = 0.18
INTENSE_STACK_SORENESS = 0.35
SKIP_HARD_ADHERENCE = 0.18
TASTE_FAMILIES: tuple[str, ...] = ("aerobic", "strength", "restorative", "calm")
TASTE_MATCH_STRESS = -0.06
TASTE_MATCH_FITNESS = 0.05
TASTE_MISS_STRESS = 0.04
TASTE_FITNESS_KEEP = 0.55

# Sign of a helpful impulse on each latent component.
_HELPFUL_SIGN: dict[str, float] = {
    "sleep_debt": -1.0,
    "fuel": 1.0,
    "fatigue": -1.0,
    "stress": -1.0,
    "soreness": -1.0,
    "fitness": 1.0,
}
_TASTE_ACTIONS: dict[str, frozenset[str]] = {
    "aerobic": frozenset({"easy_walk", "zone2"}),
    "strength": frozenset({"light_strength"}),
    "restorative": frozenset({"deload_day", "rest_day", "mobility"}),
    "calm": frozenset({"breathwork", "evening_wind_down"}),
}
_TRAINING_FAMILIES = frozenset({"aerobic", "strength", "intensity"})


@dataclass
class Latent:
    sleep_debt: float
    fuel: float
    fatigue: float
    stress: float
    soreness: float
    fitness: float

    def copy(self) -> Latent:
        return Latent(
            self.sleep_debt,
            self.fuel,
            self.fatigue,
            self.stress,
            self.soreness,
            self.fitness,
        )


def _mix(current: float, target: float) -> float:
    return (1.0 - MIX_RATE) * current + MIX_RATE * target


def recovery_score(state: Latent) -> float:
    """0–100 recovery score. Hidden from the agent. Spec §4.1."""
    overload = max(0.0, state.fatigue - 0.85)
    fuel_gap = max(0.0, 0.72 - state.fuel)
    stress_gap = max(0.0, state.stress - 0.22)
    sleep_gap = max(0.0, state.sleep_debt - 0.35)
    sore_gap = max(0.0, state.soreness - 2.0)
    raw = (
        74.0
        - 6.5 * sleep_gap
        - 28.0 * fuel_gap
        - 9.0 * (overload**1.35)
        - 22.0 * stress_gap
        - 1.6 * sore_gap
        + 10.0 * (state.fitness - 0.45)
    )
    return max(0.0, min(100.0, raw))


# Equilibrium shift is impulse / MIX_RATE. Impulses are sized so the useful
# action moves the component that type is actually short of, and so a harmful
# action pushes overload or soreness into the curved part of the score.
IMPULSES: dict[str, dict[str, float]] = {
    "sleep_extension": {"sleep_debt": -0.42, "stress": -0.03},
    "evening_wind_down": {"sleep_debt": -0.16, "stress": -0.07, "soreness": -0.15},
    "protein_meal": {"fuel": 0.16, "soreness": -0.08},
    "hydration": {"fuel": 0.05, "soreness": -0.18},
    "deload_day": {"fatigue": -0.32, "soreness": -0.55, "stress": -0.03, "fitness": -0.015},
    "rest_day": {"fatigue": -0.22, "soreness": -0.40, "stress": -0.02, "fitness": -0.025},
    "mobility": {"soreness": -0.50, "stress": -0.04, "fatigue": -0.08},
    "breathwork": {"stress": -0.16, "sleep_debt": -0.03},
    "easy_walk": {
        "stress": -0.06,
        "soreness": -0.18,
        "fatigue": -0.05,
        "fitness": 0.045,
        "fuel": -0.02,
    },
    "zone2": {
        "fitness": 0.14,
        "fatigue": 0.05,
        "fuel": -0.015,
        "soreness": 0.04,
        "sleep_debt": 0.01,
    },
    "light_strength": {"fitness": 0.10, "fatigue": 0.06, "fuel": -0.02, "soreness": 0.08},
    "hiit": {
        "fitness": 0.05,
        "fatigue": 0.36,
        "fuel": -0.06,
        "soreness": 0.85,
        "stress": 0.06,
        "sleep_debt": 0.14,
    },
}


def _clamp_latent(state: Latent) -> None:
    state.sleep_debt = min(5.0, max(0.0, state.sleep_debt))
    state.fuel = min(1.0, max(0.05, state.fuel))
    state.fatigue = min(4.0, max(0.0, state.fatigue))
    state.stress = min(1.0, max(0.0, state.stress))
    state.soreness = min(10.0, max(0.0, state.soreness))
    state.fitness = min(1.6, max(0.05, state.fitness))


def stream_rng(seed: int, user_index: int, day: int, stream: str) -> random.Random:
    """A RNG that does not depend on loop order or on which action was chosen."""
    digest = hashlib.sha256(f"{seed}|{user_index}|{day}|{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def _noise(seed: int, user_index: int, day: int, stream: str, scale: float) -> float:
    return stream_rng(seed, user_index, day, stream).gauss(0.0, scale)


def adherence_probability(adherence_trait: float, obs: Observation, action_id: str) -> float:
    action = ACTIONS[action_id]
    probability = adherence_trait
    if action.intensity >= 2 and obs.soreness >= 6.0:
        probability -= 0.30
    if action.intensity >= 3 and obs.stress >= 7.0:
        probability -= 0.15
    if action.duration_min > obs.time_budget_min:
        probability -= 0.40
    if obs.injury and action.intensity >= 2:
        probability -= 0.45
    return min(0.97, max(0.05, probability))


def apply_impulse(state: Latent, action_id: str, scale: float) -> None:
    for field, delta in IMPULSES[action_id].items():
        setattr(state, field, getattr(state, field) + scale * delta)


def mix_toward(state: Latent, setpoint: Latent) -> Latent:
    return Latent(
        sleep_debt=_mix(state.sleep_debt, setpoint.sleep_debt),
        fuel=_mix(state.fuel, setpoint.fuel),
        fatigue=_mix(state.fatigue, setpoint.fatigue),
        stress=_mix(state.stress, setpoint.stress),
        soreness=_mix(state.soreness, setpoint.soreness),
        fitness=_mix(state.fitness, setpoint.fitness),
    )


@dataclass(frozen=True)
class DayOutcome:
    start_score: float
    end_score: float
    adhered: bool
    energy_next: int
    soreness_next: float
    sleep_hours_next: float


def _energy(state: Latent, seed: int, user_index: int, day: int) -> int:
    # A proxy, not a rescaling of recovery_score. Spec §3.3.
    continuous = (
        3.4
        - 0.55 * state.sleep_debt
        - 1.6 * max(0.0, state.stress - 0.2)
        - 0.12 * max(0.0, state.soreness - 2.0)
        - 1.4 * max(0.0, 0.7 - state.fuel)
        - 0.35 * max(0.0, state.fatigue - 0.9)
        + 0.4 * state.fitness
        + _noise(seed, user_index, day, "energy", 0.35)
    )
    return int(min(5, max(1, round(continuous))))


def observe_from_latent(
    *,
    user_id: str,
    day: int,
    latent: Latent,
    injury: bool,
    time_budget_min: int,
    goal: str,
    seed: int,
    user_index: int,
) -> Observation:
    """Noisy visible context. Noise does not feed back into the latent."""
    sleep_hours = min(
        9.5,
        max(3.5, 8.0 - 1.45 * latent.sleep_debt + _noise(seed, user_index, day, "sleep", 0.18)),
    )
    soreness = min(10.0, max(0.0, latent.soreness + _noise(seed, user_index, day, "sore", 0.25)))
    stress = min(
        10.0, max(0.0, latent.stress * 10.0 + _noise(seed, user_index, day, "stress", 0.30))
    )
    load_ratio = (latent.fatigue + 0.25) / (latent.fitness + 0.35)
    load_ratio += _noise(seed, user_index, day, "load", 0.04)
    protein = min(1.0, max(0.0, latent.fuel + _noise(seed, user_index, day, "fuel", 0.02)))
    hrv_z = (
        -0.55 * latent.sleep_debt
        - 0.8 * latent.stress
        - 0.25 * max(0.0, latent.fatigue - 0.8)
        + 0.3 * latent.fitness
        + _noise(seed, user_index, day, "hrv", 0.30)
    )
    return Observation(
        user_id=user_id,
        day=day,
        sleep_hours=sleep_hours,
        hrv_z=hrv_z,
        soreness=soreness,
        stress=stress,
        load_ratio=load_ratio,
        protein_adherence=protein,
        energy=_energy(latent, seed, user_index, day),
        injury=injury,
        time_budget_min=time_budget_min,
        goal=goal,
    )


def taste_match(action_id: str, taste_family: str | None) -> bool | None:
    """True on a match, False on a training miss, None for deficit repairs or no taste."""
    if taste_family is None or action_id not in ACTIONS:
        return None
    matched = _TASTE_ACTIONS.get(taste_family, frozenset())
    if action_id in matched:
        return True
    if ACTIONS[action_id].family in _TRAINING_FAMILIES:
        return False
    return None


def _apply_scaled_impulse(
    state: Latent,
    action_id: str,
    scale: float,
    *,
    help_keep: float,
    harm_keep: float,
) -> None:
    for field, delta in IMPULSES[action_id].items():
        helpful = delta * _HELPFUL_SIGN[field] > 0.0
        keep = help_keep if helpful else harm_keep
        setattr(state, field, getattr(state, field) + scale * keep * delta)


def step(
    *,
    latent: Latent,
    setpoint: Latent,
    action_id: str | None,
    obs: Observation,
    adherence_trait: float,
    seed: int,
    user_index: int,
    day: int,
    taste_family: str | None = None,
    previous_action_id: str | None = None,
    previous_adhered: bool | None = None,
    consecutive_same: int = 0,
) -> tuple[Latent, DayOutcome]:
    """Advance one day. `action_id is None` is the no-recommendation transition.

    `consecutive_same` is how many immediately previous days already used this
    action. Zero means the action is fresh.
    """
    start = recovery_score(latent)
    advanced = mix_toward(latent, setpoint)
    adhered = False
    if action_id is not None:
        if action_id not in ACTION_IDS:
            raise KeyError(action_id)
        coin = stream_rng(seed, user_index, day, "adhere").random()
        probability = adherence_probability(adherence_trait, obs, action_id)
        if (
            previous_action_id is not None
            and previous_adhered is False
            and ACTIONS[action_id].intensity >= 2
        ):
            probability -= SKIP_HARD_ADHERENCE
        probability = min(0.97, max(0.05, probability))
        adhered = coin < probability
        scale = 1.0 if adhered else PARTIAL_ADHERENCE_SCALE
        repeats = max(0, consecutive_same)
        help_keep = HELP_REPEAT_DECAY**repeats
        harm_keep = HARM_REPEAT_DECAY**repeats
        _apply_scaled_impulse(advanced, action_id, scale, help_keep=help_keep, harm_keep=harm_keep)
        match = taste_match(action_id, taste_family)
        if match is True:
            advanced.stress += scale * help_keep * TASTE_MATCH_STRESS
            advanced.fitness += scale * help_keep * TASTE_MATCH_FITNESS
        elif match is False:
            fitness_delta = IMPULSES[action_id].get("fitness", 0.0)
            if fitness_delta > 0.0:
                advanced.fitness -= scale * help_keep * fitness_delta * (1.0 - TASTE_FITNESS_KEEP)
            advanced.stress += scale * TASTE_MISS_STRESS
        if (
            previous_action_id is not None
            and previous_action_id in ACTIONS
            and ACTIONS[previous_action_id].intensity >= 2
            and ACTIONS[action_id].intensity >= 2
        ):
            advanced.fatigue += scale * INTENSE_STACK_FATIGUE
            advanced.soreness += scale * INTENSE_STACK_SORENESS
    _clamp_latent(advanced)
    end = recovery_score(advanced)
    outcome = DayOutcome(
        start_score=start,
        end_score=end,
        adhered=adhered,
        energy_next=_energy(advanced, seed, user_index, day + 10_000),
        soreness_next=min(10.0, max(0.0, advanced.soreness)),
        sleep_hours_next=min(9.5, max(3.5, 8.0 - 1.45 * advanced.sleep_debt)),
    )
    return advanced, outcome
