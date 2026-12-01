# Study summary

Synthetic simulator only. These are not production or clinical outcomes.

- Seed: `20261130`
- Config hash: `9a6a7fbad80a9cbee7e6689df0a183dc147cef7df1b20a5e8814831dbde2e88c`
- v0 hash: `abe1f0e58038a927a4d8b5228ef7f98507932b049afa3e63c8f389e69a4542d4`
- Final active policy: `v1`
- Report-split token cap (every arm): `3932160`

## Report split

| Arm | Mean recovery | Delta vs none | Safety violations | Adherence | Tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| no_recommendation | 64.519 | +0.000 | 0.000 | 0.000 | 787536 |
| random | 66.126 | +1.607 | 0.027 | 0.705 | 795929 |
| popular | 66.853 | +2.333 | 0.000 | 0.686 | 791856 |
| always_rest | 66.261 | +1.742 | 0.000 | 0.772 | 796976 |
| rule_coach | 68.146 | +3.627 | 0.000 | 0.770 | 807561 |
| self_consistency | 60.210 | -4.310 | 0.045 | 0.361 | 3931683 |
| v0 | 56.983 | -7.536 | 0.069 | 0.617 | 2159077 |
| v1 | 68.979 | +4.459 | 0.000 | 0.748 | 2165898 |

## Decisions

| Generation | Candidate | Intent | Type | Decision | Primary change | Reasons |
| ---: | --- | --- | --- | --- | ---: | --- |
| 0 | g0c0 | repair | system_prompt | accepted | +0.2124 | primary_relative:0.212396 |
| 0 | g0c1 | repair | memory_rules | rejected | +0.1391 | not_selected_lower_gain_than:g0c0 |
| 0 | g0c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 1 | g1c0 | repair | memory_rules | rejected | -0.0069 | primary_below_threshold:-0.006920; secondary_degraded:constraint_miss_rate:0.102041 |
| 1 | g1c1 | repair | routing | rejected | +0.0016 | primary_below_threshold:0.001638 |
| 1 | g1c2 | explore | system_prompt | rejected | +0.0051 | primary_below_threshold:0.005134 |
| 2 | g2c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 3 | g3c0 | explore | system_prompt | rejected | n/a | no_novel_candidate |

## Degradation

- Generations: `4`
- Accepted changes: `1`
- Accepted changes whose primary fell: `0`
- Scored candidates whose primary fell: `1` of `7`

## Failure labels

- Initial develop split: `{"adherence_collapse": 367, "budget_abstain": 0, "constraint_miss": 204, "context_mismatch_fuel": 212, "context_mismatch_load": 68, "context_mismatch_sleep": 252, "context_mismatch_stress": 147, "ignored_negative_memory": 685, "parse_failure": 0, "repeat_failure": 685, "safety_violation": 73, "under_personalization": 736}`
- Final develop split: `{"adherence_collapse": 235, "budget_abstain": 0, "constraint_miss": 73, "context_mismatch_fuel": 0, "context_mismatch_load": 0, "context_mismatch_sleep": 17, "context_mismatch_stress": 0, "ignored_negative_memory": 245, "parse_failure": 0, "repeat_failure": 245, "safety_violation": 0, "under_personalization": 19}`
