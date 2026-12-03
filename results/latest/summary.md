# Study summary

Synthetic simulator only. These are not production or clinical outcomes.

- Seed: `20261130`
- Config hash: `ddc07cfa55aea4cc0dddec6a9ea5e269f218cb308f0d607eceff63737bfb12f1`
- v0 hash: `abe1f0e58038a927a4d8b5228ef7f98507932b049afa3e63c8f389e69a4542d4`
- Final active policy: `v5`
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
| v1 | 58.710 | -5.809 | 0.019 | 0.655 | 2159175 |
| v2 | 60.523 | -3.997 | 0.017 | 0.675 | 2159280 |
| v3 | 62.084 | -2.436 | 0.006 | 0.683 | 2159387 |
| v4 | 63.924 | -0.595 | 0.000 | 0.686 | 2159466 |
| v5 | 65.828 | +1.309 | 0.000 | 0.686 | 2159387 |

## Decisions

| Generation | Candidate | Intent | Type | Decision | Primary change | Reasons |
| ---: | --- | --- | --- | --- | ---: | --- |
| 0 | g0c0 | repair | system_prompt | accepted | +0.0309 | primary_relative:0.030926 |
| 0 | g0c1 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 1 | g1c0 | repair | feature_weighting | accepted | +0.0300 | primary_relative:0.029975 |
| 1 | g1c1 | explore | system_prompt | rejected | -0.0408 | primary_below_threshold:-0.040825; secondary_degraded:safety_violation_rate:3.450000; secondary_degraded:adherence_rate:0.131265; secondary_degraded:repeat_failure_rate:0.102857 |
| 2 | g2c0 | repair | feature_weighting | accepted | +0.0298 | primary_relative:0.029795 |
| 2 | g2c1 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |
| 3 | g3c0 | repair | feature_weighting | accepted | +0.0296 | primary_relative:0.029560 |
| 3 | g3c1 | explore | system_prompt | rejected | -0.0957 | primary_below_threshold:-0.095683; secondary_degraded:safety_violation_rate:13.437500; secondary_degraded:adherence_rate:0.161290; secondary_degraded:repeat_failure_rate:0.309955 |
| 4 | g4c0 | repair | system_prompt | accepted | +0.0253 | primary_relative:0.025325 |
| 4 | g4c1 | explore | system_prompt | rejected | +0.0000 | primary_below_threshold:0.000000 |

## Degradation

- Generations: `5`
- Accepted changes: `5`
- Accepted changes whose primary fell: `0`
- Scored candidates whose primary fell: `2` of `10`

## Failure labels

- Initial develop split: `{"adherence_collapse": 367, "budget_abstain": 0, "constraint_miss": 204, "context_mismatch_fuel": 212, "context_mismatch_load": 68, "context_mismatch_sleep": 252, "context_mismatch_stress": 147, "ignored_negative_memory": 685, "parse_failure": 0, "repeat_failure": 685, "safety_violation": 73, "under_personalization": 736}`
- Final develop split: `{"adherence_collapse": 298, "budget_abstain": 0, "constraint_miss": 204, "context_mismatch_fuel": 46, "context_mismatch_load": 0, "context_mismatch_sleep": 252, "context_mismatch_stress": 0, "ignored_negative_memory": 479, "parse_failure": 0, "repeat_failure": 479, "safety_violation": 0, "under_personalization": 534}`
