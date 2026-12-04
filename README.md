# SIPA

A self-improving personalization agent for recovery recommendations, built to show the evaluation, the rollback rule, and the token budget as clearly as the recommender.

The agent reads a person's visible day (sleep, soreness, stress, load, fueling, time, injury) and picks one action from a fixed catalog. A seeded simulator scores that action. A loop proposes small edits to the policy, keeps an edit only when a held-out window clears a configured bar, and leaves the previous policy active until that happens. Every comparison spends from the same token cap.

The owner's specification is [`specs/v1.0-self-improving-personalization-agent.docx`](specs/v1.0-self-improving-personalization-agent.docx), transcribed in [`specs/v1.0-owner.md`](specs/v1.0-owner.md). The implementation contract is [`specs/v1.0-self-improving-personalization-agent.md`](specs/v1.0-self-improving-personalization-agent.md). Departures are dated in [`specs/decisions/2026-11-30.md`](specs/decisions/2026-11-30.md) and [`specs/decisions/2026-12-04.md`](specs/decisions/2026-12-04.md).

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

Seed `20261130`, 80 users, 32 days, 8 generations. Re-running `make improve` reproduces `results/latest/`. `tests/test_frozen_study.py` does that comparison.

Report split, cap **3,932,160** tokens on every arm. 640 scored person-days. The one-call arms did not abstain. Self-consistency did, because three samples fill the cap.

| Arm | Mean recovery | Delta vs none | Safety violations | Adherence | Tokens charged |
| --- | ---: | ---: | ---: | ---: | ---: |
| no_recommendation | 64.519 | +0.000 | 0.000 | 0.000 | 787,536 |
| random | 65.813 | +1.294 | 0.027 | 0.686 | 795,929 |
| popular (`easy_walk`) | 63.168 | -1.351 | 0.000 | 0.686 | 791,856 |
| always_rest | 64.120 | -0.399 | 0.000 | 0.772 | 796,976 |
| rule_coach | 65.580 | +1.061 | 0.000 | 0.758 | 808,013 |
| self_consistency (3× v0) | 59.775 | -4.744 | 0.030 | 0.302 | 3,931,496 |
| v0 (static prompt, one call) | 56.112 | -8.408 | 0.041 | 0.539 | 2,368,633 |
| v1 | 58.043 | -6.476 | 0.023 | 0.564 | 2,368,827 |
| v2 | 60.303 | -4.216 | 0.000 | 0.602 | 2,369,051 |
| v3 | 61.986 | -2.534 | 0.000 | 0.656 | 2,369,163 |
| v4 | 64.100 | -0.419 | 0.000 | 0.692 | 2,370,084 |
| v5 | 67.516 | +2.997 | 0.000 | 0.717 | 2,371,975 |

`self_consistency` is the owner's majority-vote baseline: three charged samples of v0 under that same cap. The interpreter is deterministic, so the samples agree. It made 4,250 calls against v0's 2,560, spent 3,931,496 of the 3,932,160 cap, and abstained on 45% of scored days. Those abstentions are no-action days. v0 through v5 are each a single model call. The report shows every promoted version.

Owner §9 asks for improvement across at least five cycles. This run accepts five, and none of those five lowered the primary. On the report window v5 is 67.516, above v1 (58.043), above doing nothing (64.519), and above the coach (65.580). The gate is still 2% / 2%. Decision D15. The 30 November study, which accepted one edit, is decision D9.

v0 still starts with a high prior on intervals and almost no attention to context. On the report window it is 8.4 recovery points below doing nothing, with a 4.1% safety-violation rate and an 84.7% repeat-failure rate. v5 is the fifth promotion. Safety violations are 0 and repeat failures are 31.7%. The coach still misses the time budget less often (1.1% vs 13.6%) and is adhered to more often (75.8% vs 71.7%). The gate never compared v5 to the coach. It compared each candidate to the incumbent.

A one-shot rebalance of priors and weights, the edit the November loop accepted, scores 65.778 on this report window when scored with the same harness. It is not a candidate in this run. v5 is above it. Details are decision D15.

### What the loop accepted and rejected

Accept-split cap: **2,457,600** tokens, both arms, every comparison.

| Generation | Candidate | What it was | Decision | Accept-split primary |
| --- | --- | --- | --- | --- |
| 0 | g0c0 | Lower the hiit prior by 0.20 | **accepted** | 55.373 → 57.641 (+4.10%) |
| 0 | g0c1 | Turn on safety routing and the time-budget penalty | rejected | 55.373 → 56.840 (+2.65%), lost to g0c0 |
| 0 | g0c2 | Prose appended to the preamble | rejected | unchanged |
| 1 | g1c0 | Lower the hiit prior by another 0.20 | **accepted** | 57.641 → 60.201 (+4.44%) |
| 1 | g1c2 | Raise high-intensity priors again | rejected | 57.641 → 52.949 (−8.14%) |
| 2 | g2c0 | Lower the hiit prior by another 0.20 | **accepted** | 60.201 → 61.926 (+2.86%) |
| 3 | g3c0 | Raise every context weight by 0.50 | **accepted** | 61.926 → 64.227 (+3.72%) |
| 4 | g4c0 | Penalize an immediate repeat by 1.5 | **accepted** | 64.227 → 67.544 (+5.16%) |
| 5 | g5c0 | Develop-split preferences, with exploration left on | rejected | 67.544 → 67.594 (+0.01%), and repeat failures rose 3.8% |
| 7 | g7c0 | Nothing new left to score | rejected | not scored (`no_novel_candidate`) |

Each accepted edit also cleared the canary: 56.394 → 58.588, 58.588 → 60.542, 60.542 → 62.173, 62.173 → 64.228, 64.228 → 67.699. The pointer moved v0 → v1 → v2 → v3 → v4 → v5. Nothing was rolled back.

The preference edit is the exploration story. It writes the action each person adhered to with the highest visible energy on the develop split, and it leaves epsilon at 0.08 with a cap of 4 exploratory days per person. Those days are real recommendations. The primary move was +0.01%, under the 2% bar, and repeat failures degraded past `Y`, so the gate rejected it. The policy did not get a free explore pass on the accept split.

The chart of the promoted versions on the report window is [`results/latest/report.html`](results/latest/report.html).

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

make ci            # ruff, mypy, pytest
make test          # pytest, including a replay of the 80-user study
make eval          # Phase 1 baselines only, written to results/phase1
make improve       # configured generations, written to results/latest
make serve         # http://127.0.0.1:8733
```

`make probe` prints the constant-action response surface.

Docker, without Postgres, runs the study:

```bash
docker build -t sipa .
docker run --rm -v "$PWD/results:/results" sipa improve --out /results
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
