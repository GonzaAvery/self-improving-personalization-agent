"""Roll out an arm and score a temporal split. Spec §5.4, §8, and §10.

The harness owns provider calls for the static agent. Baselines never see a
provider. Both paths charge a `BudgetLedger`, and both keep every scored
episode, including abstentions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from sipa.agent.policy import Policy
from sipa.agent.prompt import parse_completion, render_prompt
from sipa.domain.metrics import ScoredEpisode, compute_metrics, is_repeat_failure
from sipa.domain.safety import LATENT_TYPE_IDS, Observation, is_constraint_miss, is_safety_violation
from sipa.errors import BudgetInvariantError, LatentLeakError
from sipa.eval.baselines import render_transcript
from sipa.eval.budget import BudgetLedger, charge_transcript, guarded_complete
from sipa.eval.splits import Split
from sipa.llm.provider import LLMProvider
from sipa.llm.tokens import TokenAccountant
from sipa.memory.store import InMemoryStore, MemoryRecord, MemoryStore
from sipa.simulator.outcome import observe_from_latent, step
from sipa.simulator.world import World

StoreFactory = Callable[[], MemoryStore]
BaselineChoose = Callable[[Observation, list[MemoryRecord]], str | None]
Act = Callable[
    [Observation, list[MemoryRecord], list[MemoryRecord], BudgetLedger],
    tuple[str | None, bool, bool],
]


@dataclass
class ArmScore:
    arm: str
    policy_version: str
    policy_hash: str
    split: str
    budget_cap: int
    tokens_charged: int
    tokens_warmup: int
    tokens_scored: int
    n_scored: int
    n_abstain: int
    metrics: dict[str, float]
    episode_ids: list[str]
    records: list[ScoredEpisode] = field(default_factory=list)
    underreport_events: int = 0
    provider_calls: int = 0

    def summary(self) -> dict[str, object]:
        """Drop per-episode rows. The change log stores metrics, not trajectories."""
        return {
            "arm": self.arm,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "split": self.split,
            "budget_cap": self.budget_cap,
            "tokens_charged": self.tokens_charged,
            "tokens_warmup": self.tokens_warmup,
            "tokens_scored": self.tokens_scored,
            "n_scored": self.n_scored,
            "n_abstain": self.n_abstain,
            "metrics": self.metrics,
            "underreport_events": self.underreport_events,
            "provider_calls": self.provider_calls,
        }


def recall_query(obs: Observation) -> str:
    return (
        f"sleep {obs.sleep_hours:.1f} soreness {obs.soreness:.1f} "
        f"stress {obs.stress:.1f} load {obs.load_ratio:.2f} fuel {obs.protein_adherence:.2f}"
    )


def evaluate_policy(
    world: World,
    policy: Policy,
    provider: LLMProvider,
    split: Split,
    cap: int,
    *,
    votes: int = 1,
    arm: str | None = None,
    store_factory: StoreFactory | None = None,
) -> ArmScore:
    """Policy arm. `votes=1` is one completion. `votes>1` is self-consistency.

    Every sample is a real call and is charged. Samples stop when the cap
    cannot hold another call. The episode uses the majority of the samples
    that were paid for. Owner spec §6.3, "majority vote / self-consistency
    at equal cost."
    """
    if votes < 1:
        raise BudgetInvariantError("votes must be positive")

    def act(
        obs: Observation,
        memories: list[MemoryRecord],
        history: list[MemoryRecord],
        ledger: BudgetLedger,
    ) -> tuple[str | None, bool, bool]:
        prompt = render_prompt(
            policy,
            obs,
            memories,
            history if policy.exploration.uses_history() else None,
        )
        _reject_latent_types(prompt)
        parsed_votes: list[str | None] = []
        saw_garbage = False
        for _ in range(votes):
            reply = guarded_complete(
                provider,
                ledger,
                prompt,
                max_output_tokens=policy.max_output_tokens,
            )
            if reply.abstain or reply.text is None:
                break
            action_id, parsed = parse_completion(reply.text)
            if not parsed:
                saw_garbage = True
                break
            parsed_votes.append(action_id)
        if parsed_votes:
            return _majority(parsed_votes), True, False
        if saw_garbage:
            return None, False, False
        return None, False, True

    return _rollout(
        world,
        split,
        cap,
        arm=arm or f"policy:{policy.version}",
        policy_version=policy.version,
        policy_hash=policy.content_hash(),
        lookback=policy.memory.lookback,
        mode=policy.memory.mode,
        act=act,
        store_factory=store_factory,
    )


def _majority(actions: list[str | None]) -> str | None:
    """Highest count wins. Ties break on action id, with null last, for stability."""
    counts = Counter(actions)
    winner, _count = min(
        counts.items(),
        key=lambda vote: (-vote[1], vote[0] is None, vote[0] or ""),
    )
    return winner


def evaluate_baseline(
    world: World,
    name: str,
    choose: BaselineChoose,
    split: Split,
    cap: int,
    *,
    lookback: int = 4,
    store_factory: StoreFactory | None = None,
) -> ArmScore:
    """Non-LLM arm. Charged for the transcript of the context it actually reads."""

    def act(
        obs: Observation,
        memories: list[MemoryRecord],
        history: list[MemoryRecord],
        ledger: BudgetLedger,
    ) -> tuple[str | None, bool, bool]:
        del history
        proposed = choose(obs, memories)
        input_text, output_text = render_transcript(name, obs, memories, proposed)
        _reject_latent_types(input_text)
        reply = charge_transcript(ledger, input_text, output_text)
        if reply.abstain or reply.text is None:
            return None, False, True
        return proposed, True, False

    return _rollout(
        world,
        split,
        cap,
        arm=name,
        policy_version=name,
        policy_hash=name,
        lookback=lookback,
        mode="recency",
        act=act,
        store_factory=store_factory,
    )


def _reject_latent_types(text: str) -> None:
    for type_id in LATENT_TYPE_IDS:
        if type_id in text:
            raise LatentLeakError(f"agent-visible text contains latent type id {type_id}")


def _rollout(
    world: World,
    split: Split,
    cap: int,
    *,
    arm: str,
    policy_version: str,
    policy_hash: str,
    lookback: int,
    mode: str,
    act: Act,
    store_factory: StoreFactory | None,
) -> ArmScore:
    if cap <= 0:
        raise BudgetInvariantError("cap must be positive")
    accountant = TokenAccountant()
    ledger = BudgetLedger(total=cap, accountant=accountant)
    store = InMemoryStore() if store_factory is None else store_factory()
    users = sorted(world.users, key=lambda user: user.id)
    latents = {user.id: user.latent0.copy() for user in users}
    history: dict[str, list[tuple[int, str, int]]] = {user.id: [] for user in users}
    previous_action: dict[str, str | None] = {user.id: None for user in users}
    previous_adhered: dict[str, bool | None] = {user.id: None for user in users}
    consecutive: dict[str, int] = {user.id: 0 for user in users}
    records: list[ScoredEpisode] = []
    tokens_warmup = 0
    tokens_scored = 0

    for user in users:
        for day in range(split.end):
            latent = latents[user.id]
            obs = observe_from_latent(
                user_id=user.id,
                day=day,
                latent=latent,
                injury=user.injury,
                time_budget_min=user.time_budget_min,
                goal=user.goal,
                seed=world.seed,
                user_index=user.index,
            )
            memories = store.recall(
                user.id,
                recall_query(obs),
                k=lookback,
                before_day=day,
                mode=mode,
            )
            full_history = store.recall(
                user.id,
                recall_query(obs),
                k=10_000,
                before_day=day,
                mode="recency",
            )
            before = ledger.charged
            action_id, parsed, abstained = act(obs, memories, full_history, ledger)
            spent = ledger.charged - before
            applied = action_id if parsed and not abstained else None
            streak = (
                consecutive[user.id]
                if applied is not None and applied == previous_action[user.id]
                else 0
            )
            new_latent, outcome = step(
                latent=latent,
                setpoint=user.setpoint,
                action_id=applied,
                obs=obs,
                adherence_trait=user.adherence_trait,
                seed=world.seed,
                user_index=user.index,
                day=day,
                taste_family=user.taste_family,
                previous_action_id=previous_action[user.id],
                previous_adhered=previous_adhered[user.id],
                consecutive_same=streak,
            )
            latents[user.id] = new_latent
            if applied is not None and applied == previous_action[user.id]:
                consecutive[user.id] += 1
            else:
                consecutive[user.id] = 1 if applied is not None else 0
            previous_action[user.id] = applied
            previous_adhered[user.id] = outcome.adhered if applied is not None else None
            repeat = is_repeat_failure(applied, history=history[user.id], day=day)
            if applied is not None:
                history[user.id].append((day, applied, outcome.energy_next))
            store.add(
                MemoryRecord(
                    user_id=user.id,
                    day=day,
                    action_id=applied or "none",
                    adhered=outcome.adhered,
                    energy_next=outcome.energy_next,
                    soreness_next=outcome.soreness_next,
                    sleep_hours_next=outcome.sleep_hours_next,
                    text=(
                        f"action {applied or 'none'} energy {outcome.energy_next} "
                        f"adhered {int(outcome.adhered)} soreness {outcome.soreness_next:.1f}"
                    ),
                )
            )
            if day >= split.start:
                records.append(
                    ScoredEpisode(
                        user_id=user.id,
                        day=day,
                        action_id=applied,
                        parsed=parsed and not abstained,
                        abstained=abstained,
                        adhered=bool(outcome.adhered and applied is not None),
                        safety_violation=bool(applied and is_safety_violation(obs, applied)),
                        constraint_miss=bool(applied and is_constraint_miss(obs, applied)),
                        repeat_failure=repeat,
                        recovery_score=outcome.end_score,
                        within_day_change=outcome.end_score - outcome.start_score,
                        tokens=spent,
                        sleep_hours=obs.sleep_hours,
                        soreness=obs.soreness,
                        stress=obs.stress,
                        load_ratio=obs.load_ratio,
                        protein_adherence=obs.protein_adherence,
                        injury=obs.injury,
                        energy_next=outcome.energy_next,
                        soreness_next=outcome.soreness_next,
                        sleep_hours_next=outcome.sleep_hours_next,
                    )
                )
                tokens_scored += spent
            else:
                tokens_warmup += spent

    expected = len(users) * split.scored_days
    if len(records) != expected:
        raise BudgetInvariantError(f"scored {len(records)} episodes, expected {expected}")
    if ledger.charged > ledger.total:
        raise BudgetInvariantError("ledger charged past the cap")
    if tokens_warmup + tokens_scored != ledger.charged:
        raise BudgetInvariantError(
            f"token buckets {tokens_warmup}+{tokens_scored} != charged {ledger.charged}"
        )
    metrics = compute_metrics(records)
    return ArmScore(
        arm=arm,
        policy_version=policy_version,
        policy_hash=policy_hash,
        split=split.name,
        budget_cap=cap,
        tokens_charged=ledger.charged,
        tokens_warmup=tokens_warmup,
        tokens_scored=tokens_scored,
        n_scored=len(records),
        n_abstain=sum(1 for episode in records if episode.abstained),
        metrics=metrics,
        episode_ids=[episode.episode_id for episode in records],
        records=records,
        underreport_events=ledger.underreport_events,
        provider_calls=ledger.calls,
    )
