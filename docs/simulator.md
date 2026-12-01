# Simulator

Spec §3. Every number in `results/` is a measurement of this simulator. None of them is a production outcome or a clinical result.

## Population

`build_users(n, seed)` is a pure function. The committed study uses seed `20261130` and 80 users.

| Latent type | Count in the study | What the world presses on |
| --- | ---: | --- |
| `sleep_limited` | 21 | Chronic sleep debt |
| `underfueled` | 18 | Low fuel |
| `stress_dominant` | 15 | High stress |
| `overtrained` | 11 | Fatigue and soreness |
| `steady` | 9 | Mild maintenance load |
| `sedentary_reentry` | 6 | Low fitness |

The agent never receives the type id, the latent vector, or the recovery score. It receives noisy proxies: sleep hours, HRV z-score, soreness, stress, load ratio, protein adherence, energy, an injury flag, a time budget, and a short goal string. The goal strings do not contain type ids. Observation noise does not feed back into the latent.

## Update

Each day the latent mixes halfway toward the type's set-point and then receives an action impulse. The impulse is scaled by 1 when the user adheres and by 0.15 when they do not. A no-action day applies the mix only.

The adherence coin is drawn from `(seed, user, day)` and does not depend on which action was chosen. The threshold depends on the action, the visible strain, the injury flag, and whether the action fits the time budget.

The recovery score is a nonlinear function of the latent, clipped to `[0, 100]`. The nonlinearity is what makes an action useful for one type and useless for another: fueling only scores once fuel is below 0.72, overload only scores once fatigue is above 0.85, and so on. `tests/test_simulator.py` locks the ordering (sleep extension beats an easy walk beats intervals for a sleep-limited user, and the analogous orderings for the other types) and checks that constant-action rollouts almost never sit on the 0 or 100 rail.

## Constant-action surface

Mean end-of-day score by latent type, holding one action fixed for 18 days, on the study population. This is a probe of the outcome model. It is not the gated metric, and the agent is not allowed to read it.

| type | none | sleep | wind-down | protein | deload | rest | breathwork | walk | zone2 | strength | hiit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overtrained | 58.3 | 61.6 | 62.9 | 59.1 | 65.8 | 63.6 | 61.6 | 61.5 | 58.6 | 57.8 | 48.7 |
| sedentary_reentry | 69.9 | 71.3 | 72.2 | 70.1 | 70.9 | 70.5 | 71.9 | 72.2 | 71.5 | 70.9 | 64.3 |
| sleep_limited | 64.4 | 69.6 | 68.0 | 64.6 | 66.3 | 65.6 | 66.4 | 66.9 | 65.7 | 65.2 | 56.7 |
| steady | 76.8 | 77.9 | 78.2 | 77.0 | 77.6 | 77.4 | 77.9 | 78.5 | 78.1 | 77.7 | 70.2 |
| stress_dominant | 62.8 | 65.1 | 66.7 | 63.0 | 64.7 | 64.1 | 68.5 | 65.4 | 64.2 | 63.6 | 56.4 |
| underfueled | 62.0 | 63.9 | 64.5 | 69.0 | 63.8 | 63.2 | 63.6 | 63.4 | 63.0 | 62.3 | 52.6 |

Reading the rows: deload is the best constant action for overtrained users, sleep extension for sleep-limited users, breathwork for stress-dominant users, and a protein meal for underfueled users. Intervals are the worst constant action in every row. For steady users an easy walk is slightly ahead of zone 2. The full grid, including hydration, mobility, and evening wind-down, is `results/latest/response_surface.json`.

`sipa probe` prints the same kind of grid for a population you choose.

## Starting policy

`policies/v0.yaml` puts a prior of 2.20 on `hiit` and keeps feature weights at or below 0.20. On a mild day the interpreter selects `hiit`. That is a product bug the loop is allowed to repair. It is why v0 scores below the no-recommendation arm in the study.
