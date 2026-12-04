"""Prompt control surface, acceptance, and the pointer. Spec §4.4, §5.1, §6."""

from __future__ import annotations

import json

import pytest

from sipa.agent.decide import choose
from sipa.agent.policy import load_policy
from sipa.agent.prompt import render_prompt
from sipa.config import repo_root
from sipa.domain.metrics import PRIMARY_METRIC
from sipa.domain.safety import LATENT_TYPE_IDS, Observation
from sipa.errors import ProviderError
from sipa.eval.acceptance import judge_acceptance, judge_canary
from sipa.eval.harness import ArmScore
from sipa.improve.attribution import AttributionView
from sipa.improve.loop import _decision_for, _select, _Trial
from sipa.improve.proposer import propose
from sipa.llm.deterministic import DeterministicProvider
from sipa.llm.factory import build_provider
from tests.conftest import mild_observation, tiny_config


def _metrics(score: float, *, safety: float = 0.0, adherence: float = 0.8) -> dict[str, float]:
    return {
        PRIMARY_METRIC: score,
        "mean_within_day_change": 0.0,
        "safety_violation_rate": safety,
        "adherence_rate": adherence,
        "constraint_miss_rate": 0.0,
        "repeat_failure_rate": 0.0,
        "parse_success_rate": 1.0,
        "abstain_rate": 0.0,
        "n_scored": 10.0,
    }


def test_exploration_is_deterministic_and_stays_safe() -> None:
    from sipa.agent.explore import explore_today
    from sipa.agent.policy import Exploration
    from sipa.domain.safety import is_constraint_miss, is_safety_violation

    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    exploring = policy.model_copy(
        update={
            "exploration": Exploration(
                enabled=True,
                epsilon=0.20,
                ucb_c=0.35,
                learning_rate=1.0,
                seed=20261130,
                max_explores=4,
            )
        }
    )
    base = mild_observation()
    fields = base.as_dict()
    fields.update({"injury": True, "soreness": 9.0, "load_ratio": 1.6, "time_budget_min": 20})
    injured = base.__class__(**fields)
    explore_day = next(
        day
        for day in range(40)
        if explore_today(
            seed=20261130,
            user_id=injured.user_id,
            day=day,
            epsilon=0.20,
            max_explores=4,
        )
    )
    obs = injured.__class__(**{**injured.as_dict(), "day": explore_day})
    first = choose(exploring, obs, [])
    assert first.action_id == choose(exploring, obs, []).action_id
    assert first.action_id != choose(policy, obs, []).action_id
    assert is_safety_violation(obs, first.action_id) is False
    assert is_constraint_miss(obs, first.action_id) is False
    late = injured.__class__(**{**injured.as_dict(), "day": 40})
    assert choose(exploring, late, []).action_id == choose(policy, late, []).action_id


def test_v0_proposal_shaves_the_dominant_prior() -> None:
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    candidates = propose(
        policy,
        {"under_personalization": 10, "repeat_failure": 8, "safety_violation": 1},
        generation=1,
    )
    repairs = [candidate for candidate in candidates if candidate.intent == "repair"]
    assert repairs
    assert repairs[0].policy.action_priors.hiit == pytest.approx(2.0)
    assert repairs[0].policy.action_priors.hiit > 1.0


def test_v0_mild_day_selects_hiit() -> None:
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    assert choose(policy, mild_observation(), []).action_id == "hiit"


def test_v0_call_fits_under_the_published_allowance() -> None:
    from sipa.llm.tokens import TokenAccountant

    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    prompt = render_prompt(policy, mild_observation(), [])
    completion = DeterministicProvider().complete(prompt, max_output_tokens=80).text
    accountant = TokenAccountant()
    assert accountant.count(prompt) + accountant.count(completion) <= 1536


def test_prompt_is_the_control_surface() -> None:
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    obs = mild_observation()
    prompt = render_prompt(policy, obs, [])
    for type_id in LATENT_TYPE_IDS:
        assert type_id not in prompt
    start = prompt.index("<policy-json>\n") + len("<policy-json>\n")
    end = prompt.index("\n</policy-json>")
    payload = json.loads(prompt[start:end])
    payload["action_priors"]["sleep_extension"] = 50.0
    tampered = prompt[:start] + json.dumps(payload, sort_keys=True) + prompt[end:]
    response = DeterministicProvider().complete(tampered, max_output_tokens=80)
    assert json.loads(response.text)["action_id"] == "sleep_extension"


def test_prose_edit_does_not_move_the_stand_in() -> None:
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    candidates = propose(
        policy,
        {"context_mismatch_sleep": 8, "safety_violation": 5, "under_personalization": 3},
        generation=0,
    )
    assert 1 <= len(candidates) <= 3
    explores = [candidate for candidate in candidates if candidate.intent == "explore"]
    assert explores
    obs = mild_observation()
    assert choose(explores[0].policy, obs, []).action_id == choose(policy, obs, []).action_id
    assert explores[0].change_type == "system_prompt"


def test_acceptance_threshold_and_secondary_guardrail() -> None:
    cfg = tiny_config().acceptance
    improved = judge_acceptance(_metrics(60.0), _metrics(62.0), cfg)
    assert improved.ok
    assert improved.primary_relative == pytest.approx((62.0 - 60.0) / 60.0)
    short = judge_acceptance(_metrics(60.0), _metrics(60.5), cfg)
    assert short.ok is False
    assert any(reason.startswith("primary_below_threshold") for reason in short.reasons)
    unsafe = judge_acceptance(_metrics(60.0, safety=0.10), _metrics(63.0, safety=0.20), cfg)
    assert unsafe.ok is False
    assert any("safety_violation_rate" in reason for reason in unsafe.reasons)


def test_canary_is_a_non_regression_not_a_second_improvement_bar() -> None:
    cfg = tiny_config().acceptance
    flat = judge_canary(_metrics(60.0), _metrics(60.0), cfg)
    assert flat.ok
    small_dip = judge_canary(_metrics(60.0), _metrics(59.5), cfg)
    assert small_dip.ok
    big_dip = judge_canary(_metrics(60.0), _metrics(57.0), cfg)
    assert big_dip.ok is False


def _arm_score(recovery: float, safety: float = 0.0) -> ArmScore:
    return ArmScore(
        arm="policy:v0",
        policy_version="v0",
        policy_hash="hash",
        split="accept",
        budget_cap=100,
        tokens_charged=40,
        tokens_warmup=10,
        tokens_scored=30,
        n_scored=4,
        n_abstain=0,
        metrics=_metrics(recovery, safety=safety),
        episode_ids=["u0000:0"],
    )


def _trial(candidate_id: str, recovery: float, *, ok: bool, canary_ok: bool | None) -> _Trial:
    from sipa.improve.proposer import Candidate

    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    candidate = Candidate(
        id=candidate_id,
        change_type="routing",
        intent="repair",
        description="edit",
        targets=["safety_violation"],
        policy=policy,
    )
    return _Trial(
        candidate=candidate,
        budget_cap=100,
        accept_incumbent=_arm_score(50.0),
        accept_candidate=_arm_score(recovery),
        accept_judgment_ok=ok,
        accept_judgment_reasons=[] if ok else ["primary_below_threshold:0"],
        accept_judgment_relative=(recovery - 50.0) / 50.0,
        canary_incumbent=_arm_score(50.0) if canary_ok is not None else None,
        canary_candidate=_arm_score(recovery if canary_ok else 40.0)
        if canary_ok is not None
        else None,
        canary_ok=canary_ok,
        canary_reasons=[] if canary_ok is not False else ["canary_primary_regressed:-0.2"],
    )


def test_failed_canary_does_not_become_the_selection() -> None:
    rejected = _trial("g0c0", 50.2, ok=False, canary_ok=None)
    rolled = _trial("g0c1", 55.0, ok=True, canary_ok=False)
    kept = _trial("g0c2", 54.0, ok=True, canary_ok=True)
    chosen = _select([rejected, rolled, kept])
    assert chosen == "g0c2"
    assert _decision_for(rolled, chosen)[0] == "rolled_back"
    assert _decision_for(rejected, chosen)[0] == "rejected"
    assert _decision_for(kept, chosen)[0] == "accepted"


def test_attribution_view_has_no_score_field() -> None:
    assert "recovery_score" not in AttributionView.__dataclass_fields__
    assert "latent_type" not in AttributionView.__dataclass_fields__


def test_hosted_provider_is_refused_without_allow_paid() -> None:
    with pytest.raises(ProviderError):
        build_provider("openai", allow_paid=False)


def test_tiny_loop_is_deterministic_and_respects_the_cap() -> None:
    from sipa.llm.deterministic import DeterministicProvider
    from sipa.simulator.world import build_world
    from sipa.study import run_study

    cfg = tiny_config()
    provider = DeterministicProvider()
    left = run_study(cfg, provider, generations=2)
    right = run_study(cfg, provider, generations=2)
    assert [change.as_dict() for change in left.improvement.changes] == [  # type: ignore[union-attr]
        change.as_dict()
        for change in right.improvement.changes  # type: ignore[union-attr]
    ]
    caps = {change.budget_cap for change in left.improvement.changes}  # type: ignore[union-attr]
    assert len(caps) == 1
    active = left.improvement.active.version  # type: ignore[union-attr]
    assert all(
        change.active_after == active or change.generation == 0
        for change in left.improvement.changes
    )  # type: ignore[union-attr]
    # The pointer only moves forward through accepted versions, and v0 remains
    # the parent of generation 0.
    assert left.improvement.changes[0].parent_version == "v0"  # type: ignore[union-attr]
    scored_hashes = [
        change.policy_hash
        for change in left.improvement.changes  # type: ignore[union-attr]
        if "no_novel_candidate" not in change.reasons and change.policy_hash
    ]
    assert len(scored_hashes) == len(set(scored_hashes))
    assert left.report["v0"].budget_cap == left.report["rule_coach"].budget_cap
    assert left.world.seed == build_world(cfg.n_users, cfg.seed).seed
    for type_id in LATENT_TYPE_IDS:
        assert type_id not in json.dumps(mild_observation().as_dict())


def test_sleep_weights_can_override_the_hiit_prior() -> None:
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    tired = Observation(
        user_id="u0002",
        day=4,
        sleep_hours=4.6,
        hrv_z=-1.2,
        soreness=3.0,
        stress=3.0,
        load_ratio=1.0,
        protein_adherence=0.7,
        energy=2,
        injury=False,
        time_budget_min=30,
        goal="Finish a 10K this spring",
    )
    weighted = policy.model_copy(
        update={
            "feature_weights": policy.feature_weights.model_copy(update={"low_sleep": 2.0}),
            "action_priors": policy.action_priors.model_copy(
                update={"hiit": 0.1, "sleep_extension": 1.2}
            ),
        }
    )
    assert choose(policy, tired, []).action_id == "hiit"
    assert choose(weighted, tired, []).action_id == "sleep_extension"
