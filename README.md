# SIPA

A self-improving personalization agent for recovery recommendations, built to show the evaluation, the rollback rule, and the token budget as clearly as the recommender.

The agent reads a person's visible day (sleep, soreness, stress, load, fueling, time, injury) and picks one action from a fixed catalog. A seeded simulator scores that action. A loop proposes small edits to the policy, keeps an edit only when a held-out window clears a configured bar, and leaves the previous policy active until that happens. Every comparison spends from the same token cap.

The owner's specification is [`specs/v1.0-self-improving-personalization-agent.docx`](specs/v1.0-self-improving-personalization-agent.docx), transcribed in [`specs/v1.0-owner.md`](specs/v1.0-owner.md). The implementation contract is [`specs/v1.0-self-improving-personalization-agent.md`](specs/v1.0-self-improving-personalization-agent.md). Departures are dated in [`specs/decisions/2026-11-30.md`](specs/decisions/2026-11-30.md) and [`specs/decisions/2026-12-03.md`](specs/decisions/2026-12-03.md).

The numbers below are the run in [`results/latest/summary.md`](results/latest/summary.md). They are measurements of the simulator on the deterministic interpreter. They are not clinical results, not production traffic, and not a hosted-LLM study. `--allow-paid` was not used.

## What is running

The default provider parses the policy JSON out of the system prompt and scores actions with a fixed affinity table. It is not a hosted model. Token counts are `tiktoken` `cl100k_base` counts of the exact strings. An OpenAI-compatible provider sits behind the same interface and stays off unless you pass `--allow-paid` and set `SIPA_LLM_API_KEY`. CI never has a key. The committed study did not take that path.

There is no weight update and no multi-agent framework. The path to a hosted model, Postgres, and logged outcomes is [spec §13](specs/v1.0-self-improving-personalization-agent.md) and [`docs/design-decisions.md`](docs/design-decisions.md).

## Architecture

```mermaid
flowchart LR
  subgraph world [Simulator, sealed]
    Pop[Seeded users]
    Model[Outcome model]
  end
  subgraph policy [Versioned policy]
    Prompt[Preamble and priors]
    Weights[Feature weights]
    Rules[Memory rules and routing]
  end
  Mem[Episodic memory]
  Prov[Provider]
  Harness[Equal-budget harness]
  Gate[Accept gate then canary]
  Log[Change log]

  Pop --> Harness
  Model --> Harness
  Prompt --> Prov
  Weights --> Prov
  Rules --> Prov
  Mem --> Prov
  Prov --> Harness
  Harness --> Gate
  Gate -->|promote or keep| policy
  Gate --> Log
```

Phase 1 is the static policy, the memory, the outcome log, the harness, and the baselines. Phase 2 is the loop, and it calls the Phase 1 harness. Phase 3 is packaging, CI, and this write-up.

The temporal cut, for a 32-day horizon:

| Split | Scored days | Used for |
| --- | --- | --- |
| develop | 0–11 | Failure labels only |
| accept | 12–19 | The gate |
| canary | 20–23 | Rollback check |
| report | 24–31 | The table below |

The token cap charges every day from 0 through the end of the split, including warm-up. See [`docs/equal-budget.md`](docs/equal-budget.md).

The report window is not an input to the loop.

## Equal budget and rollback

A comparison names one cap. Both arms receive it. The cap is `users × days_called × 1536`. Warm-up days are charged. If a call does not fit, the episode abstains and stays in the denominator, so an arm cannot win by skipping people.

Provider-reported usage cannot undercut the measured count. A reported `1` token on a long completion is ignored, and if the real text does not fit, the answer is thrown away. The tests that fail when this is broken are listed in [`docs/equal-budget.md`](docs/equal-budget.md).

The previous policy stays active until a candidate passes two checks:

1. On the accept split, mean recovery improves by at least 2% relative, and no secondary (safety, adherence, time-budget misses, repeated failures, parse success) gets worse by more than 2% relative.
2. On the canary split, the primary does not regress by more than 2%, and the same secondary bound holds.

Fail the first check and the decision is `rejected`. Fail the second and the decision is `rolled_back`. At most one candidate is promoted per generation.

## Measured run

Seed `20261130`, 80 users, 32 days, 5 generations. Re-running `make improve` reproduces `results/latest/`. `tests/test_frozen_study.py` does that comparison.

Report split, cap **3,932,160** tokens on every arm. 640 scored person-days. The one-call arms did not abstain. Self-consistency did, because three samples fill the cap.

| Arm | Mean recovery | Delta vs none | Safety violations | Adherence | Tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| no_recommendation | 64.519 | +0.000 | 0.000 | 0.000 | 787,536 |
| random | 66.126 | +1.607 | 0.027 | 0.705 | 795,929 |
| popular (`easy_walk`) | 66.853 | +2.333 | 0.000 | 0.686 | 791,856 |
| always_rest | 66.261 | +1.742 | 0.000 | 0.772 | 796,976 |
| rule_coach | 68.146 | +3.627 | 0.000 | 0.770 | 807,561 |
| self_consistency (3× v0) | 60.210 | -4.310 | 0.045 | 0.361 | 3,931,683 |
| v0 (static prompt, one call) | 56.983 | -7.536 | 0.069 | 0.617 | 2,159,077 |
| v1 | 58.710 | -5.809 | 0.019 | 0.655 | 2,159,175 |
| v2 | 60.523 | -3.997 | 0.017 | 0.675 | 2,159,280 |
| v3 | 62.084 | -2.436 | 0.006 | 0.683 | 2,159,387 |
| v4 | 63.924 | -0.595 | 0.000 | 0.686 | 2,159,466 |
| v5 | 65.828 | +1.309 | 0.000 | 0.686 | 2,159,387 |

`self_consistency` is the owner's majority-vote baseline: three charged samples of v0 under that same cap. The interpreter is deterministic, so the samples agree. It made 4,662 calls against v0's 2,560, spent 3,931,683 of the 3,932,160 cap, and abstained on 40% of scored days. Those abstentions are no-action days, which is why its score (60.210) sits between v0 and doing nothing. v0 through v5 are each a single model call. The previous best version is the incumbent the loop compares against; the report shows every promoted version.

Owner §9 asks for improvement across at least five cycles. This run accepts five, one per generation, and none of those five lowered the primary. The bar was not lowered: each accept-split gain is between 2.53% and 3.09%, against X = 2% and Y = 2%. Two explore candidates did lower the primary and were rejected. Nothing was rolled back. The 30 November study, which accepted one edit in four generations, is decision D9. This run is decision D13.

v0 is still the starting policy: a high prior on intervals and almost no attention to context. On the report window it is 7.5 recovery points below doing nothing, with a 6.9% safety-violation rate and an 84.8% repeat-failure rate. v5 is the fifth promotion. It is 1.3 points above doing nothing, safety violations are 0, and repeat failures are 60.9%. It does not beat the hand-written coach (65.828 vs 68.146). The coach still misses the time budget less often (0.6% vs 21.3%) and is adhered to more often (77.0% vs 68.6%). The gate never compared v5 to the coach or to doing nothing. It compared each candidate to the incumbent on the accept split, then checked the canary.

Realized token use is not the same number on every arm. The cap is. v5 spent 2,159,387 of the shared 3,932,160 report cap; v0 spent 2,159,077. Both are one call per person-day.

### What the loop accepted and rejected

Accept-split cap: **2,457,600** tokens, both arms, every comparison.

| Generation | Candidate | What it was | Decision | Accept-split primary |
| --- | --- | --- | --- | --- |
| 0 | g0c0 | Lower the interval prior from 2.20 to 2.00 | **accepted** | 56.902 → 58.661 (+3.09%) |
| 0 | g0c1 | Prose appended to the preamble, no numeric change | rejected | 56.902 → 56.902 (+0.00%) |
| 1 | g1c0 | Raise the low-energy weight from 0.15 to 0.40 | **accepted** | 58.661 → 60.420 (+3.00%) |
| 1 | g1c1 | Explore: raise the interval prior again | rejected | 58.661 → 56.267 (−4.08%), safety and adherence also degraded |
| 2 | g2c0 | Cut the interval prior to 1.90 and raise the high-load weight to 0.30 | **accepted** | 60.420 → 62.220 (+2.98%) |
| 2 | g2c1 | Prose again, on v2 | rejected | unchanged, and 144,000 more tokens than v2 |
| 3 | g3c0 | Raise the high-stress weight from 0.15 to 0.40 | **accepted** | 62.220 → 64.059 (+2.96%) |
| 3 | g3c1 | Explore: raise the interval prior again | rejected | 62.220 → 56.267 (−9.57%), safety, adherence, and repeats degraded |
| 4 | g4c0 | Lower the interval prior from 1.90 to 1.60 | **accepted** | 64.059 → 65.681 (+2.53%) |
| 4 | g4c1 | Prose again, on v4 | rejected | unchanged, and 144,000 more tokens than v4 |

Each accepted edit also cleared the canary: 57.404 → 59.133, 59.133 → 60.904, 60.904 → 62.345, 62.345 → 64.055, 64.055 → 65.773. The pointer moved v0 → v1 → v2 → v3 → v4 → v5. No canary failed, so nothing was rolled back.

The prose candidate is the budget story in one row. Same decisions as v0, 1,489,023 tokens against v0's 1,345,023, primary change 0, rejected. Later prose edits do the same thing on the new incumbent: same actions, 144,000 extra tokens, rejected.

The report-window chart for every promoted version is [`results/latest/report.html`](results/latest/report.html).

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

make ci            # ruff, mypy, pytest
make test          # pytest, including a replay of the 80-user study
make eval          # Phase 1 baselines only, written to results/phase1
make improve       # five generations, written to results/latest
make serve         # http://127.0.0.1:8733
```

`make probe` prints the constant-action response surface.

Docker, without Postgres, runs the study:

```bash
docker build -t sipa .
docker run --rm -v "$PWD/results:/results" sipa improve --generations 5 --out /results
```

Postgres with pgvector is optional and is not required for the study or for CI:

```bash
docker compose up -d db
SIPA_DATABASE_URL=postgresql://sipa:sipa@127.0.0.1:54329/sipa sipa memory-check
```

The check inserts two vectors and asks `<=>` for the nearest one.

## Layout

```
specs/v1.0-self-improving-personalization-agent.docx owner's v1.0 specification
specs/v1.0-owner.md                                  transcription of that document
specs/decisions/2026-11-30.md                        dated departures
specs/v1.0-self-improving-personalization-agent.md   implementation contract
specs/traceability.md                                spec → module → test
policies/v0.yaml                                     starting policy
config/default.yaml                                  seed, splits, X, Y, allowance
src/sipa/simulator/                                  population and outcome model
src/sipa/agent/                                      policy, prompt, interpreter
src/sipa/llm/                                        accountant and providers
src/sipa/memory/                                     in-process, SQLite, pgvector
src/sipa/eval/                                       cap, harness, baselines, gate
src/sipa/improve/                                    labels, proposer, loop
src/sipa/study.py                                    Phase 1 then Phase 2
results/latest/                                      the run this README quotes
docs/                                                decisions, budget, simulator
```

## License

MIT. See [LICENSE](LICENSE).
