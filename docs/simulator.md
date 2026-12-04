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

Four further effects use round constants. They are not fit to the acceptance bar.

- Helpful impulse components habituate. The n-th consecutive day of the same action keeps `0.55 ** n` of each helpful component. Harmful components do not: a repeated interval still adds its fatigue, soreness, and sleep debt.
- Two days in a row at intensity 2 or higher add fatigue `0.18` and soreness `0.35`, scaled by adherence.
- A skipped recommendation lowers the next hard ask's adherence probability by `0.18`.
- Each person draws a hidden taste family from `(seed, user, "taste")`: `aerobic`, `strength`, `restorative`, or `calm`. The draw does not reshuffle latent type. A matching action nudges stress down by `0.06` and fitness up by `0.05`. A non-matching training action keeps `0.55` of its positive fitness impulse and adds stress `0.04`. Taste is not on the observation.

The recovery score is a nonlinear function of the latent, clipped to `[0, 100]`. The nonlinearity is what makes an action useful for one type and useless for another: fueling only scores once fuel is below 0.72, overload only scores once fatigue is above 0.85, and so on. `tests/test_simulator.py` locks the ordering that still holds (a type's repair beats an easy walk beats intervals, and intervals lose for the steady and sedentary rows) and checks that constant-action rollouts almost never sit on the 0 or 100 rail. A separate test locks that a helpful component shrinks on a repeat and a harmful one does not.

## Constant-action surface

Mean end-of-day score by latent type, holding one action fixed for 18 days, on the study population. This is a probe of the outcome model. It is not the gated metric, and the agent is not allowed to read it. Because helpful effects habituate, a constant action sits close to doing nothing. Intervals stay worst because their harm does not habituate.

| type | none | sleep | wind-down | protein | deload | rest | breathwork | walk | zone2 | strength | hiit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overtrained | 58.3 | 58.9 | 58.9 | 58.6 | 59.0 | 58.6 | 59.0 | 57.1 | 54.6 | 54.2 | 46.7 |
| sedentary_reentry | 69.9 | 70.2 | 70.4 | 69.9 | 70.1 | 69.9 | 70.5 | 69.4 | 68.5 | 68.5 | 61.7 |
| sleep_limited | 64.4 | 65.0 | 65.0 | 64.4 | 64.5 | 64.2 | 65.0 | 63.9 | 62.3 | 62.3 | 53.0 |
| steady | 76.8 | 77.0 | 77.2 | 76.8 | 76.8 | 76.6 | 77.2 | 76.2 | 75.1 | 75.0 | 66.4 |
| stress_dominant | 62.8 | 63.4 | 63.6 | 62.9 | 63.0 | 62.8 | 63.7 | 62.0 | 60.9 | 61.0 | 54.5 |
| underfueled | 62.0 | 62.4 | 62.6 | 62.9 | 62.2 | 62.0 | 62.5 | 60.5 | 58.9 | 58.6 | 48.7 |

Reading the rows: repeating the "right" action barely beats doing nothing, and repeating zone 2 or strength loses to rest, because the benefit fades and back-to-back hard days add fatigue. Intervals are the worst constant action in every row. The full grid, including hydration and mobility, is `results/latest/response_surface.json`.

`sipa probe` prints the same kind of grid for a population you choose.

## Starting policy

`policies/v0.yaml` puts a prior of 2.20 on `hiit` and keeps feature weights at or below 0.20. On a mild day the interpreter selects `hiit`. That is a product bug the loop is allowed to repair. It is why v0 scores below the no-recommendation arm in the study.
