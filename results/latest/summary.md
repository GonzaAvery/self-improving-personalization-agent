# Study summary

Synthetic simulator only. These are not production or clinical outcomes.

- Seed: `20261130`
- Config hash: `5464b06a642410c7e9503e0c3606cd3d4254d91201c3f6a8d15c42cc11e81d8b`
- v0 hash: `b30106985b5be74760b3fcea15670f927777cadf8e3103543c687eb84a9b0c5a`
- Final active policy: `v5`
- Report-split token cap (every arm): `3932160`

## Report split

| Arm | Mean recovery | Delta vs none | Safety violations | Adherence | Tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| no_recommendation | 64.519 | +0.000 | 0.000 | 0.000 | 787536 |
| random | 65.813 | +1.294 | 0.027 | 0.686 | 795929 |
| popular | 63.168 | -1.351 | 0.000 | 0.686 | 791856 |
| always_rest | 64.120 | -0.399 | 0.000 | 0.772 | 796976 |
| rule_coach | 65.580 | +1.061 | 0.000 | 0.758 | 808013 |
| self_consistency | 59.775 | -4.744 | 0.030 | 0.302 | 3931496 |
| v0 | 56.112 | -8.408 | 0.041 | 0.539 | 2368633 |
| v1 | 58.043 | -6.476 | 0.023 | 0.564 | 2368827 |
| v2 | 60.303 | -4.216 | 0.000 | 0.602 | 2369051 |
| v3 | 61.986 | -2.534 | 0.000 | 0.656 | 2369163 |
| v4 | 64.100 | -0.419 | 0.000 | 0.692 | 2370084 |
| v5 | 67.516 | +2.997 | 0.000 | 0.717 | 2371975 |

## Decisions

| Generation | Candidate | Intent | Type | Decision | Primary change | Reasons |
| ---: | --- | --- | --- | --- | ---: | --- |
| 0 | g0c0 | repair | system_prompt | accepted | +0.0410 | primary_relative:0.040966 |
| 0 | g0c1 | repair | routing | rejected | +0.0265 | not_selected_lower_gain_than:g0c0 |
| 0 | g0c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 1 | g1c0 | repair | system_prompt | accepted | +0.0444 | primary_relative:0.044418 |
| 1 | g1c1 | repair | routing | rejected | +0.0206 | not_selected_lower_gain_than:g1c0 |
| 1 | g1c2 | explore | system_prompt | rejected | -0.0814 | primary_below_threshold:-0.081399; secondary_degraded:safety_violation_rate:4.800000; secondary_degraded:adherence_rate:0.190722; secondary_degraded:repeat_failure_rate:0.119926 |
| 2 | g2c0 | repair | system_prompt | accepted | +0.0286 | primary_relative:0.028641 |
| 2 | g2c1 | repair | routing | rejected | +0.0143 | primary_below_threshold:0.014252 |
| 2 | g2c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 3 | g3c0 | repair | feature_weighting | accepted | +0.0372 | primary_relative:0.037165 |
| 3 | g3c1 | repair | routing | rejected | +0.0080 | primary_below_threshold:0.007951; secondary_degraded:repeat_failure_rate:0.027027 |
| 3 | g3c2 | explore | system_prompt | rejected | -0.1450 | primary_below_threshold:-0.144955; secondary_degraded:safety_violation_rate:13.593750; secondary_degraded:adherence_rate:0.266355; secondary_degraded:repeat_failure_rate:0.261954 |
| 4 | g4c0 | repair | memory_rules | accepted | +0.0516 | primary_relative:0.051647 |
| 4 | g4c1 | repair | routing | rejected | +0.0034 | primary_below_threshold:0.003446 |
| 4 | g4c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 5 | g5c0 | repair | exploration | rejected | +0.0001 | primary_below_threshold:0.000113; secondary_degraded:repeat_failure_rate:0.038462 |
| 5 | g5c1 | repair | routing | rejected | +0.0051 | primary_below_threshold:0.005129 |
| 5 | g5c2 | explore | system_prompt | rejected | -0.0734 | primary_below_threshold:-0.073441; secondary_degraded:safety_violation_rate:0.781250; secondary_degraded:adherence_rate:0.065502; secondary_degraded:constraint_miss_rate:0.379310; secondary_degraded:repeat_failure_rate:0.778846 |
| 6 | g6c2 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 7 | g7c0 | explore | system_prompt | rejected | n/a | no_novel_candidate |

## Degradation

- Generations: `8`
- Accepted changes: `5`
- Accepted changes whose primary fell: `0`
- Scored candidates whose primary fell: `3` of `19`

## Failure labels

- Initial develop split: `{"adherence_collapse": 413, "budget_abstain": 0, "constraint_miss": 204, "context_mismatch_fuel": 191, "context_mismatch_load": 65, "context_mismatch_sleep": 252, "context_mismatch_stress": 132, "ignored_negative_memory": 696, "parse_failure": 0, "repeat_failure": 696, "safety_violation": 49, "under_personalization": 690}`
- Final develop split: `{"adherence_collapse": 266, "budget_abstain": 0, "constraint_miss": 130, "context_mismatch_fuel": 0, "context_mismatch_load": 0, "context_mismatch_sleep": 61, "context_mismatch_stress": 0, "ignored_negative_memory": 266, "parse_failure": 0, "repeat_failure": 266, "safety_violation": 0, "under_personalization": 152}`
