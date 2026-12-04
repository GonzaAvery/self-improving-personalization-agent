# Design decisions

The owner's specification is `specs/v1.0-self-improving-personalization-agent.docx` (transcription: `specs/v1.0-owner.md`). Dated departures are `specs/decisions/2026-11-30.md`. This note is the engineering write-up of those decisions. `specs/traceability.md` is the index from the implementation contract to modules and tests.

## Primary metric

A day-over-day change `R_end - R_start` settles near zero for any stable regimen, so it cannot rank policies. The gated primary is the mean end-of-day recovery score on a 0–100 scale. `recovery_delta_vs_none` is the same ranking shifted by the no-recommendation mean, and the report prints both.

The acceptance percentage uses the score. With scores near 60, the configured 2% bar is on the order of one recovery point. The denominator is `max(abs(old), 1.0)` so a near-zero baseline still has a defined ratio. There is no extra absolute hurdle on top of that. Spec §4.4.

Degradation of a secondary fails only when it is strictly greater than `Y`. Improvement passes when it is greater than or equal to `X`. Defaults are `X = 0.02` and `Y = 0.02`.

## The default provider is an interpreter

`DeterministicProvider` parses `<policy-json>`, `<context-json>`, and `<memory-json>` out of the prompt and runs `choose`. It does not close over a `Policy` object. Rewriting a prior inside the prompt changes the action. That is `test_prompt_is_the_control_surface`.

The affinity table in `sipa/agent/affinity.py` is a fixed inductive bias. It does not import the outcome model. The import seal is `test_agent_and_proposer_do_not_import_the_outcome_model`.

Prose in the preamble is part of the system prompt and is charged as tokens. The interpreter does not read it. A prose-only candidate is a real explore edit. On this provider it does not move decisions, the token count goes up, and the gate rejects it. A hosted model might respond to the same prose. The harness would not change.

The hosted provider is `OpenAICompatibleProvider`. It is refused unless the CLI is given `--allow-paid`, and it reads `SIPA_LLM_API_KEY` from the environment. The key is not a field on the config that gets written to `results/`. CI uses the interpreter.

## Held-out cuts

Days are half-open and cover the horizon:

| Split | Days | Role |
| --- | --- | --- |
| develop | `[0, 12)` | Failure labels and proposal |
| accept | `[12, 20)` | The acceptance gate |
| canary | `[20, 24)` | Non-regression after the gate |
| report | `[24, 32)` | Published numbers |

The report split is not passed to the attributor, the proposer, the gate, or the canary. An evaluation rolls forward from day 0 so memory and latent state exist, charges those calls, and scores only the days inside the split.

Noise streams are keyed by `(seed, user, day, stream)` and do not depend on the action. Arms share common random numbers. Evaluating arm A then arm B matches evaluating B then A.

## One promotion per generation

Every candidate in a generation is compared to the same incumbent. Among those that pass the accept gate and the canary, the largest accept-split primary gain is promoted. Ties break on a lower safety-violation rate, then on candidate id.

A candidate that fails the accept gate is `rejected`. A candidate that passes the accept gate and fails the canary is `rolled_back`, and the pointer stays. A candidate that passes both and loses the within-generation comparison is `rejected` with reason `not_selected_lower_gain_than:<id>`.

The pointer is one assignment after the canary returns.

The canary uses `X` and `Y` as a non-regression test. It does not demand a second improvement.

On seed `20261130` the canary did not roll anything back. The five accepted edits moved the canary score 56.394 → 58.588 → 60.542 → 62.173 → 64.228 → 67.699. The rollback branch is covered by `test_failed_canary_does_not_become_the_selection`.

## Do not re-score a policy already judged

The proposer will offer the same repair for as long as the same failure label leads. Once a content hash has been judged in the run, a later generation does not spend the accept-split budget on it again. If nothing novel remains, the log records `no_novel_candidate` and charges nothing. Generation 3 of the committed study is that row.

## Memory

Rollouts use the in-process store. SQLite implements the same `recall` contract and is what the parity test runs. PostgreSQL stores a `vector(64)` column, an HNSW index, and answers `<=>` in `sipa memory-check`. Ranking for `recency` and `hybrid` is in-process so the backends match. The vector is a deterministic hashed bag of tokens, 64 dimensions, with no embedding API.

Recall takes `before_day` and cannot return that day or a later one.

## Safety is product logic

The safety rules in `sipa/domain/safety.py` use visible fields. The metric and a policy with `routing.force_safe` both call them. The outcome model stays in `sipa/simulator` and is not imported by the agent.

## Owner baselines and the five-cycle bar

`self_consistency` is three charged samples of v0 under the same cap as every other arm. On the deterministic interpreter the three samples agree, so the vote matches v0 until the cap runs out. The single-model baseline is the one-call agent. Domain references (no action, random, popular, rest, rule coach) are additional. Decision D5.

The 30 November study did not meet the owner's five-cycle bar. That run is decision D9. The 4 December study does: five accepted cycles, and the final policy is ahead of that run's v1, of doing nothing, and of the coach on the report window. Decision D15. The gate was not lowered.

Routing in this code is the safety and time-budget switch, not a choice between a cheap model and a strong model. Decision D6.

## What this is not

No weight update, no reward model, no multi-agent runtime. The production path in spec §13 is to replace the provider, the memory backend, and the outcome function. The cap, the splits, the gate, and the log stay.
