"""Accept gate and canary non-regression. Spec §4.4 and §6.4."""

from __future__ import annotations

from dataclasses import dataclass

from sipa.config import AcceptanceConfig
from sipa.domain.metrics import HIGHER_IS_BETTER, LOWER_IS_BETTER, PRIMARY_METRIC, SECONDARY_METRICS


@dataclass(frozen=True)
class Judgment:
    ok: bool
    reasons: list[str]
    primary_relative: float
    secondary_relative: dict[str, float]


def relative_change(old: float, new: float, floor: float) -> float:
    """`(new - old) / max(abs(old), floor)`. Spec §4.4."""
    return (new - old) / max(abs(old), floor)


def _degradation(name: str, old: float, new: float, floor: float) -> float:
    if name in HIGHER_IS_BETTER:
        return (old - new) / max(abs(old), floor)
    if name in LOWER_IS_BETTER:
        return (new - old) / max(abs(old), floor)
    raise KeyError(name)


def judge_acceptance(
    incumbent: dict[str, float],
    candidate: dict[str, float],
    cfg: AcceptanceConfig,
) -> Judgment:
    """Primary must clear X. Each secondary must not degrade by more than Y."""
    reasons: list[str] = []
    rel = relative_change(
        incumbent[PRIMARY_METRIC],
        candidate[PRIMARY_METRIC],
        cfg.primary_relative_floor,
    )
    if rel < cfg.primary_min_relative_improvement:
        reasons.append(f"primary_below_threshold:{rel:.6f}")
    secondary: dict[str, float] = {}
    for name in SECONDARY_METRICS:
        degrade = _degradation(name, incumbent[name], candidate[name], cfg.secondary_floors[name])
        secondary[name] = degrade
        if degrade > cfg.secondary_max_relative_degradation:
            reasons.append(f"secondary_degraded:{name}:{degrade:.6f}")
    return Judgment(
        ok=not reasons, reasons=reasons, primary_relative=rel, secondary_relative=secondary
    )


def judge_canary(
    incumbent: dict[str, float],
    candidate: dict[str, float],
    cfg: AcceptanceConfig,
) -> Judgment:
    """Canary is a non-regression test, not a second demand to improve. Spec §6.4."""
    reasons: list[str] = []
    rel = relative_change(
        incumbent[PRIMARY_METRIC],
        candidate[PRIMARY_METRIC],
        cfg.primary_relative_floor,
    )
    if -rel > cfg.primary_min_relative_improvement:
        reasons.append(f"canary_primary_regressed:{rel:.6f}")
    secondary: dict[str, float] = {}
    for name in SECONDARY_METRICS:
        degrade = _degradation(name, incumbent[name], candidate[name], cfg.secondary_floors[name])
        secondary[name] = degrade
        if degrade > cfg.secondary_max_relative_degradation:
            reasons.append(f"canary_secondary_degraded:{name}:{degrade:.6f}")
    return Judgment(
        ok=not reasons, reasons=reasons, primary_relative=rel, secondary_relative=secondary
    )
