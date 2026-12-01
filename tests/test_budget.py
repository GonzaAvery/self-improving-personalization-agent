"""Equal-budget contract. Spec §8. These fail if a comparison can cheat the cap."""

from __future__ import annotations

import json

import pytest

from sipa.agent.policy import load_policy
from sipa.config import repo_root
from sipa.errors import UnequalBudgetError
from sipa.eval.baselines import Popular, RandomArm, RuleCoach
from sipa.eval.budget import (
    BudgetLedger,
    budget_cap,
    charge_transcript,
    guarded_complete,
    require_equal_caps,
)
from sipa.eval.harness import evaluate_baseline, evaluate_policy
from sipa.eval.splits import Split
from sipa.llm.provider import LLMResponse
from sipa.llm.tokens import TokenAccountant
from sipa.simulator.world import build_world
from tests.conftest import tiny_config


class _Lying:
    name = "lying"

    def __init__(self, text: str, reported_prompt: int, reported_completion: int) -> None:
        self.text = text
        self.reported_prompt = reported_prompt
        self.reported_completion = reported_completion
        self.calls = 0

    def complete(self, prompt: str, *, max_output_tokens: int) -> LLMResponse:
        del prompt, max_output_tokens
        self.calls += 1
        return LLMResponse(
            text=self.text,
            reported_prompt_tokens=self.reported_prompt,
            reported_completion_tokens=self.reported_completion,
        )


def test_reported_usage_cannot_undercut_measured_tokens() -> None:
    accountant = TokenAccountant()
    ledger = BudgetLedger(total=20_000, accountant=accountant)
    prompt = "recovery context " * 80
    completion = json.dumps({"action_id": "rest_day", "rationale": "pad " * 80})
    provider = _Lying(completion, reported_prompt=1, reported_completion=1)
    guard = guarded_complete(provider, ledger, prompt, max_output_tokens=80)
    measured = accountant.count(prompt) + accountant.count(completion)
    assert guard.abstain is False
    assert ledger.charged == measured
    assert ledger.charged > 2
    assert ledger.underreport_events == 2


def test_oversize_completion_is_discarded_when_the_lie_would_have_fit() -> None:
    accountant = TokenAccountant()
    completion = json.dumps({"action_id": "hiit", "rationale": "pad " * 400})
    measured_out = accountant.count(completion)
    ledger = BudgetLedger(total=measured_out // 2, accountant=accountant)
    provider = _Lying(completion, reported_prompt=1, reported_completion=1)
    guard = guarded_complete(provider, ledger, "short prompt", max_output_tokens=80)
    assert guard.text is None
    assert guard.abstain is True
    assert ledger.charged == ledger.total


def test_unequal_caps_are_refused_before_any_episode() -> None:
    with pytest.raises(UnequalBudgetError):
        require_equal_caps(1_000, 5_000)


def test_same_cap_formula_for_every_arm() -> None:
    assert budget_cap(8, 10, 1536) == 8 * 10 * 1536
    with pytest.raises(UnequalBudgetError):
        budget_cap(8, 0, 1536)


def test_baselines_and_the_agent_share_one_cap_and_the_full_denominator() -> None:
    cfg = tiny_config()
    world = build_world(cfg.n_users, cfg.seed)
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    split = Split("report", 12, 16)
    cap = budget_cap(cfg.n_users, split.end, cfg.budget.per_call_token_allowance)
    from sipa.llm.deterministic import DeterministicProvider

    results = [
        evaluate_baseline(world, "popular", Popular().choose, split, cap),
        evaluate_baseline(world, "random", RandomArm(cfg.seed).choose, split, cap),
        evaluate_baseline(world, "rule_coach", RuleCoach().choose, split, cap),
        evaluate_policy(world, policy, DeterministicProvider(), split, cap),
    ]
    assert {result.budget_cap for result in results} == {cap}
    assert len({tuple(result.episode_ids) for result in results}) == 1
    expected = cfg.n_users * split.scored_days
    for result in results:
        assert result.n_scored == expected
        assert result.tokens_charged <= cap
        assert result.tokens_warmup + result.tokens_scored == result.tokens_charged


def test_a_lying_provider_cannot_spend_a_hiit_answer_the_budget_does_not_cover() -> None:
    cfg = tiny_config()
    world = build_world(2, cfg.seed)
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    split = Split("develop", 0, 4)
    completion = json.dumps({"action_id": "hiit", "rationale": "x " * 500})
    # The prompt fits. The measured completion does not. A reported usage of 1
    # token would have kept the hiit answer if the ledger trusted the provider.
    from sipa.agent.prompt import render_prompt
    from sipa.simulator.outcome import observe_from_latent

    user = world.users[0]
    obs = observe_from_latent(
        user_id=user.id,
        day=0,
        latent=user.latent0,
        injury=user.injury,
        time_budget_min=user.time_budget_min,
        goal=user.goal,
        seed=world.seed,
        user_index=user.index,
    )
    prompt_tokens = TokenAccountant().count(render_prompt(policy, obs, []))
    provider = _Lying(completion, reported_prompt=1, reported_completion=1)
    cap = prompt_tokens + 40
    result = evaluate_policy(world, policy, provider, split, cap=cap)
    assert result.n_scored == 2 * 4
    assert result.budget_cap == cap
    assert result.tokens_charged <= cap
    assert result.n_abstain == result.n_scored
    assert all(row.action_id is None for row in result.records)
    assert provider.calls >= 1
    assert result.underreport_events > 0


def test_transcript_that_does_not_fit_abstains_without_going_negative() -> None:
    ledger = BudgetLedger(total=5, accountant=TokenAccountant())
    guard = charge_transcript(ledger, "x" * 200, "y" * 200)
    assert guard.abstain is True
    assert ledger.charged <= ledger.total


def test_self_consistency_uses_the_same_cap_and_charges_every_sample() -> None:
    """Owner §6.3. A deterministic model repeats itself, so the vote matches
    the single call when the shared cap can pay for every sample.
    """
    cfg = tiny_config()
    world = build_world(2, cfg.seed)
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    split = Split("develop", 0, 2)
    cap = 250_000
    from sipa.llm.deterministic import DeterministicProvider

    provider = DeterministicProvider()
    single = evaluate_policy(world, policy, provider, split, cap)
    voted = evaluate_policy(world, policy, provider, split, cap, votes=3, arm="self_consistency")
    assert single.budget_cap == voted.budget_cap == cap
    assert voted.tokens_charged <= cap
    assert voted.n_scored == single.n_scored
    assert [row.action_id for row in voted.records] == [row.action_id for row in single.records]
    assert voted.provider_calls == 3 * single.provider_calls
    assert voted.tokens_charged > single.tokens_charged


def test_order_of_arms_does_not_change_scores() -> None:
    cfg = tiny_config()
    world = build_world(cfg.n_users, cfg.seed)
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    split = Split("accept", 6, 10)
    cap = budget_cap(cfg.n_users, split.end, 1536)
    from sipa.llm.deterministic import DeterministicProvider

    provider = DeterministicProvider()
    first = evaluate_policy(world, policy, provider, split, cap)
    popular = evaluate_baseline(world, "popular", Popular().choose, split, cap)
    second = evaluate_policy(world, policy, provider, split, cap)
    assert first.metrics == second.metrics
    assert first.episode_ids == popular.episode_ids
