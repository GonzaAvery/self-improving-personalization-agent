# Equal-budget evaluation

Spec §8. This is the contract the harness enforces.

## What is equal

A comparison names one positive integer cap. Every arm in that comparison receives that cap. `require_equal_caps` raises `UnequalBudgetError` before any episode runs if the caps differ.

The cap for a split is:

```
n_users * split_end_day * per_call_token_allowance
```

`split_end_day` is the exclusive end of the split. Calls on warm-up days, from day 0 up to the start of the split, are charged to the same cap. The default allowance is 1536 tokens. It was chosen so a v0 prompt, a short catalog, and five memory rows fit in one call. It was not fit to a result after the fact.

For the default study that is:

| Split | Days called | Cap |
| --- | ---: | ---: |
| develop | 12 | 1,474,560 |
| accept | 20 | 2,457,600 |
| canary | 24 | 2,949,120 |
| report | 32 | 3,932,160 |

Each candidate is compared with a fresh cap. Candidates do not share a remaining balance.

## What is counted

The accountant is `tiktoken` encoding `cl100k_base`, applied to the exact string passed to the provider and the exact string returned. That encoding is the accounting standard for every provider, including ones that are not OpenAI models. It measures text. It is not a vendor invoice.

If a provider reports usage, the charge on each side is `max(measured, reported)`. A report below the measured count is stored as an under-report and does not reduce the charge.

The string that is charged as input is the string the provider receives. There is no second, longer prompt.

Non-LLM baselines are charged for the transcript they actually read and emit: the arm name, the visible context, the memory they were given, and the action JSON. They are not billed for the agent's preamble. The cap is what is equal. Consumption is recorded and is allowed to differ.

## What happens at the cap

Episodes are visited in user-major order: users in id order, days ascending inside a user. That order is part of the contract, because a tight cap decides who is served.

- If the input does not fit, the provider is not called, the episode abstains, and nothing is added for that episode.
- If the input fits and the output does not, the charge fills the cap, the answer is discarded, and the episode abstains.
- `charged <= cap` after every evaluation.
- `tokens_warmup + tokens_scored == charged`.
- The scored list length is `n_users * (split.end - split.start)` for every arm. Abstentions stay in the denominator. An arm cannot look better by skipping hard days.

An abstention applies the no-action transition, counts as a parse failure, and counts as not adhered.

## Tests that fail if this is cheated

`tests/test_budget.py`:

| Test | Cheat it catches |
| --- | --- |
| `test_reported_usage_cannot_undercut_measured_tokens` | Provider reports 1 token for a long prompt and completion. The charge is the measured count. |
| `test_oversize_completion_is_discarded_when_the_lie_would_have_fit` | A long completion that reports 1 token is discarded and the cap is filled. |
| `test_a_lying_provider_cannot_spend_a_hiit_answer_the_budget_does_not_cover` | The same lie inside a rollout. The hiit answer is not applied. Every scored episode is still present. |
| `test_unequal_caps_are_refused_before_any_episode` | A comparison with two different caps does not run. |
| `test_baselines_and_the_agent_share_one_cap_and_the_full_denominator` | Phase 1 arms share a cap, an episode id list, and a denominator. |
| `test_order_of_arms_does_not_change_scores` | Scoring arm A then arm B matches scoring A alone. |

The frozen study adds a measured example. On the accept split, a prose-only edit of v0 used 1,489,023 tokens against the incumbent's 1,345,023. The decisions did not change. The primary relative change was 0, and the gate rejected it. The cap on both sides was 2,457,600.
