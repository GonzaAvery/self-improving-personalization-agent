"""Generational improvement. Spec §6.

The active policy pointer moves only after a candidate has passed the accept
gate and the canary. A failed canary is recorded as `rolled_back` and leaves
the pointer where it was. Develop-split views are the only records the
attributor and the proposer see.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sipa.agent.policy import Policy
from sipa.config import AppConfig
from sipa.domain.metrics import PRIMARY_METRIC
from sipa.eval.acceptance import judge_acceptance, judge_canary
from sipa.eval.budget import budget_cap, require_equal_caps
from sipa.eval.harness import ArmScore, evaluate_policy
from sipa.eval.splits import Split, splits_from_config
from sipa.improve.attribution import AttributionView, attribute
from sipa.improve.proposer import Candidate, propose
from sipa.llm.provider import LLMProvider
from sipa.simulator.world import World


@dataclass
class ChangeRecord:
    generation: int
    candidate_id: str
    parent_version: str
    change_type: str
    intent: str
    description: str
    targets: list[str]
    decision: str
    reasons: list[str]
    budget_cap: int
    tokens_incumbent: int
    tokens_candidate: int
    metrics_incumbent: dict[str, float]
    metrics_candidate: dict[str, float]
    primary_relative: float
    canary_metrics_incumbent: dict[str, float] | None
    canary_metrics_candidate: dict[str, float] | None
    active_after: str
    policy_hash: str

    def as_dict(self) -> dict[str, object]:
        return {
            "generation": self.generation,
            "candidate_id": self.candidate_id,
            "parent_version": self.parent_version,
            "change_type": self.change_type,
            "intent": self.intent,
            "description": self.description,
            "targets": self.targets,
            "decision": self.decision,
            "reasons": self.reasons,
            "budget_cap": self.budget_cap,
            "tokens_incumbent": self.tokens_incumbent,
            "tokens_candidate": self.tokens_candidate,
            "metrics_incumbent": self.metrics_incumbent,
            "metrics_candidate": self.metrics_candidate,
            "primary_relative": self.primary_relative,
            "canary_metrics_incumbent": self.canary_metrics_incumbent,
            "canary_metrics_candidate": self.canary_metrics_candidate,
            "active_after": self.active_after,
            "policy_hash": self.policy_hash,
        }


@dataclass
class ImprovementRun:
    active: Policy
    versions: list[Policy]
    changes: list[ChangeRecord] = field(default_factory=list)
    initial_failure_counts: dict[str, int] = field(default_factory=dict)
    final_failure_counts: dict[str, int] = field(default_factory=dict)


class EvalCache:
    """Deterministic evals are a pure function of policy, split, cap, and seed."""

    def __init__(self, world: World, provider: LLMProvider) -> None:
        self._world = world
        self._provider = provider
        self._store: dict[tuple[str, str, int], ArmScore] = {}

    def get(self, policy: Policy, split: Split, cap: int) -> ArmScore:
        key = (policy.content_hash(), split.name, cap)
        cached = self._store.get(key)
        if cached is not None:
            return cached
        scored = evaluate_policy(self._world, policy, self._provider, split, cap)
        self._store[key] = scored
        return scored


def run_improvement(
    cfg: AppConfig,
    world: World,
    policy: Policy,
    provider: LLMProvider,
    *,
    generations: int | None = None,
) -> ImprovementRun:
    splits = splits_from_config(cfg)
    cache = EvalCache(world, provider)
    active = policy.model_copy(deep=True)
    versions = [active]
    changes: list[ChangeRecord] = []
    total_generations = cfg.generations if generations is None else generations
    initial_counts: dict[str, int] | None = None
    # A content hash already judged in this run is not scored again. Spec §6.2.
    tried: set[str] = {active.content_hash()}

    for generation in range(total_generations):
        parent_version = active.version
        print(f"generation {generation}: active {parent_version}", flush=True)
        develop = cache.get(active, splits["develop"], _cap(cfg, splits["develop"]))
        views = [_episode_view(episode) for episode in develop.records]
        counts = attribute(views)
        if initial_counts is None:
            initial_counts = dict(counts)
        candidates = propose(active, counts, generation=generation, views=views)
        novel = [
            candidate for candidate in candidates if candidate.policy.content_hash() not in tried
        ]
        if not novel:
            changes.append(
                _not_scored(
                    generation=generation,
                    parent_version=parent_version,
                    active_version=active.version,
                    budget_cap=_cap(cfg, splits["accept"]),
                    description=(
                        "No novel edit. Every candidate repeated a policy already judged "
                        "in this run, so the accept split was not scored again."
                    ),
                )
            )
            continue
        for candidate in novel:
            tried.add(candidate.policy.content_hash())
        evaluated = _evaluate_generation(cfg, cache, splits, active, novel)
        promoted_id = _select(evaluated)
        if promoted_id is not None:
            winner = next(trial for trial in evaluated if trial.candidate.id == promoted_id)
            active = winner.candidate.policy.model_copy(
                update={"version": f"v{len(versions)}"}, deep=True
            )
            versions.append(active)
        for trial in evaluated:
            decision, reasons = _decision_for(trial, promoted_id)
            changes.append(
                ChangeRecord(
                    generation=generation,
                    candidate_id=trial.candidate.id,
                    parent_version=parent_version,
                    change_type=trial.candidate.change_type,
                    intent=trial.candidate.intent,
                    description=trial.candidate.description,
                    targets=trial.candidate.targets,
                    decision=decision,
                    reasons=reasons,
                    budget_cap=trial.budget_cap,
                    tokens_incumbent=trial.accept_incumbent.tokens_charged,
                    tokens_candidate=trial.accept_candidate.tokens_charged,
                    metrics_incumbent=trial.accept_incumbent.metrics,
                    metrics_candidate=trial.accept_candidate.metrics,
                    primary_relative=trial.accept_judgment.primary_relative,
                    canary_metrics_incumbent=(
                        None if trial.canary_incumbent is None else trial.canary_incumbent.metrics
                    ),
                    canary_metrics_candidate=(
                        None if trial.canary_candidate is None else trial.canary_candidate.metrics
                    ),
                    active_after=active.version,
                    policy_hash=trial.candidate.policy.content_hash(),
                )
            )

    final_develop = cache.get(active, splits["develop"], _cap(cfg, splits["develop"]))
    final_counts = attribute([_episode_view(episode) for episode in final_develop.records])
    return ImprovementRun(
        active=active,
        versions=versions,
        changes=changes,
        initial_failure_counts=initial_counts or {},
        final_failure_counts=final_counts,
    )


@dataclass
class _Trial:
    candidate: Candidate
    budget_cap: int
    accept_incumbent: ArmScore
    accept_candidate: ArmScore
    accept_judgment_ok: bool
    accept_judgment_reasons: list[str]
    accept_judgment_relative: float
    canary_incumbent: ArmScore | None
    canary_candidate: ArmScore | None
    canary_ok: bool | None
    canary_reasons: list[str]

    @property
    def accept_judgment(self) -> _JudgmentView:
        return _JudgmentView(self.accept_judgment_relative)


@dataclass(frozen=True)
class _JudgmentView:
    primary_relative: float


def _evaluate_generation(
    cfg: AppConfig,
    cache: EvalCache,
    splits: dict[str, Split],
    incumbent: Policy,
    candidates: list[Candidate],
) -> list[_Trial]:
    accept_cap = _cap(cfg, splits["accept"])
    canary_cap = _cap(cfg, splits["canary"])
    accept_incumbent = cache.get(incumbent, splits["accept"], accept_cap)
    evaluated: list[_Trial] = []
    for candidate in candidates:
        accept_candidate = cache.get(candidate.policy, splits["accept"], accept_cap)
        require_equal_caps(accept_incumbent.budget_cap, accept_candidate.budget_cap, accept_cap)
        if accept_incumbent.episode_ids != accept_candidate.episode_ids:
            raise RuntimeError("accept split episode ids diverged between arms")
        judgment = judge_acceptance(
            accept_incumbent.metrics, accept_candidate.metrics, cfg.acceptance
        )
        canary_incumbent: ArmScore | None = None
        canary_candidate: ArmScore | None = None
        canary_ok: bool | None = None
        canary_reasons: list[str] = []
        if judgment.ok:
            canary_incumbent = cache.get(incumbent, splits["canary"], canary_cap)
            canary_candidate = cache.get(candidate.policy, splits["canary"], canary_cap)
            require_equal_caps(canary_incumbent.budget_cap, canary_candidate.budget_cap, canary_cap)
            if canary_incumbent.episode_ids != canary_candidate.episode_ids:
                raise RuntimeError("canary episode ids diverged between arms")
            canary_judgment = judge_canary(
                canary_incumbent.metrics, canary_candidate.metrics, cfg.acceptance
            )
            canary_ok = canary_judgment.ok
            canary_reasons = list(canary_judgment.reasons)
        evaluated.append(
            _Trial(
                candidate=candidate,
                budget_cap=accept_cap,
                accept_incumbent=accept_incumbent,
                accept_candidate=accept_candidate,
                accept_judgment_ok=judgment.ok,
                accept_judgment_reasons=list(judgment.reasons),
                accept_judgment_relative=judgment.primary_relative,
                canary_incumbent=canary_incumbent,
                canary_candidate=canary_candidate,
                canary_ok=canary_ok,
                canary_reasons=canary_reasons,
            )
        )
    return evaluated


def _select(evaluated: list[_Trial]) -> str | None:
    """Id of the candidate to promote, or None. Spec §6.4."""
    survivors = [trial for trial in evaluated if trial.accept_judgment_ok and trial.canary_ok]
    if not survivors:
        return None
    survivors.sort(
        key=lambda trial: (
            -trial.accept_judgment_relative,
            trial.accept_candidate.metrics["safety_violation_rate"],
            trial.candidate.id,
        )
    )
    return survivors[0].candidate.id


def _decision_for(trial: _Trial, promoted_id: str | None) -> tuple[str, list[str]]:
    if not trial.accept_judgment_ok:
        return "rejected", list(trial.accept_judgment_reasons)
    if trial.canary_ok is False:
        return "rolled_back", list(trial.canary_reasons) or ["canary_failed"]
    if trial.candidate.id == promoted_id:
        return "accepted", [f"primary_relative:{trial.accept_judgment_relative:.6f}"]
    return "rejected", [f"not_selected_lower_gain_than:{promoted_id}"]


def _not_scored(
    *,
    generation: int,
    parent_version: str,
    active_version: str,
    budget_cap: int,
    description: str,
) -> ChangeRecord:
    return ChangeRecord(
        generation=generation,
        candidate_id=f"g{generation}c0",
        parent_version=parent_version,
        change_type="system_prompt",
        intent="explore",
        description=description,
        targets=[],
        decision="rejected",
        reasons=["no_novel_candidate"],
        budget_cap=budget_cap,
        tokens_incumbent=0,
        tokens_candidate=0,
        metrics_incumbent={},
        metrics_candidate={},
        primary_relative=0.0,
        canary_metrics_incumbent=None,
        canary_metrics_candidate=None,
        active_after=active_version,
        policy_hash="",
    )


def _cap(cfg: AppConfig, split: Split) -> int:
    return budget_cap(cfg.n_users, split.end, cfg.budget.per_call_token_allowance)


def _episode_view(episode: object) -> AttributionView:
    # Local import keeps the metrics type explicit without a cycle.
    from sipa.domain.metrics import ScoredEpisode

    if not isinstance(episode, ScoredEpisode):
        raise TypeError("attribution views are built only from scored episodes")
    return AttributionView(
        user_id=episode.user_id,
        day=episode.day,
        action_id=episode.action_id,
        parsed=episode.parsed,
        abstained=episode.abstained,
        adhered=episode.adhered,
        safety_violation=episode.safety_violation,
        constraint_miss=episode.constraint_miss,
        repeat_failure=episode.repeat_failure,
        sleep_hours=episode.sleep_hours,
        soreness=episode.soreness,
        stress=episode.stress,
        load_ratio=episode.load_ratio,
        protein_adherence=episode.protein_adherence,
        injury=episode.injury,
        energy_next=episode.energy_next,
        soreness_next=episode.soreness_next,
        sleep_hours_next=episode.sleep_hours_next,
    )


def primary_score(score: ArmScore) -> float:
    return score.metrics[PRIMARY_METRIC]
