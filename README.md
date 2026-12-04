# SIPA

A self-improving personalization agent for recovery recommendations, built to show the evaluation, the rollback rule, and the token budget as clearly as the recommender.

The agent reads a person's visible day (sleep, soreness, stress, load, fueling, time, injury) and picks one action from a fixed catalog. A seeded simulator scores that action. A loop proposes small edits to the policy, keeps an edit only when a held-out window clears a configured bar, and leaves the previous policy active until that happens. Every comparison spends from the same token cap.

The owner's specification is [`specs/v1.0-self-improving-personalization-agent.docx`](specs/v1.0-self-improving-personalization-agent.docx), transcribed in [`specs/v1.0-owner.md`](specs/v1.0-owner.md). The implementation contract is [`specs/v1.0-self-improving-personalization-agent.md`](specs/v1.0-self-improving-personalization-agent.md). Departures are dated in [`specs/decisions/`](specs/decisions/).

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

Seed `20261130`, 80 users, 32 days, 4 generations. Re-running `make improve` reproduces `results/latest/`. `tests/test_frozen_study.py` does that comparison.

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
| v1 | 68.979 | +4.459 | 0.000 | 0.748 | 2,165,898 |

`self_consistency` is the owner's majority-vote baseline: three charged samples of v0 under that same cap. The interpreter is deterministic, so the samples agree. It made 4,662 calls against v0's 2,560, spent 3,931,683 of the 3,932,160 cap, and abstained on 40% of scored days. Those abstentions are no-action days, which is why its score (60.210) sits between v0 and doing nothing. v0 and v1 are each a single model call. The previous best version is the incumbent the loop compares against; the report shows both v0 and v1.

The owner's success criterion of improvement across at least five cycles is not met. This run is four generations and one acceptance. One scored candidate lowered the primary and was rejected. No accepted change lowered it. Details are decision D9.

v0 is the starting policy: a high prior on intervals and almost no attention to context. On the report window it is 7.5 recovery points below doing nothing, with a 6.9% safety-violation rate and an 84.8% repeat-failure rate. v1 is the one promoted policy. It is 4.5 points above doing nothing, safety violations are 0, and repeat failures fall to 30.6%. It also edges the hand-written coach on the primary (68.979 vs 68.146). The coach still misses the time budget less often (0.6% vs 7.0%) and is adhered to slightly more often (77.0% vs 74.8%). The gate never compared v1 to the coach. It compared v1 to v0.

### What the loop accepted and rejected

Accept-split cap: **2,457,600** tokens, both arms, every comparison.

| Generation | Candidate | What it was | Decision | Accept-split primary |
| --- | --- | --- | --- | --- |
| 0 | g0c0 | Rebalance priors off intervals and raise context weights | **accepted** | 56.902 → 68.987 (+21.24%) |
| 0 | g0c1 | Block actions that were followed by very low energy | rejected | 56.902 → 64.817 (+13.91%), lost to g0c0 |
| 0 | g0c2 | Prose appended to the preamble, no numeric change | rejected | 56.902 → 56.902 (+0.00%) |
| 1 | g1c0 | The memory block, now on top of v1 | rejected | 68.987 → 68.510 (−0.69%), and time-budget misses rose 10.2% |
| 1 | g1c1 | Prefer shorter actions and penalize over-budget ones | rejected | 68.987 → 69.100 (+0.16%), under the 2% bar |
| 1 | g1c2 | Explore: raise the interval prior again | rejected | 68.987 → 69.342 (+0.51%), under the 2% bar |
| 2 | g2c2 | Prose again, on v1 | rejected | unchanged, and 144,000 more tokens than v1 |
| 3 | g3c0 | Nothing new left to score | rejected | not scored (`no_novel_candidate`) |

g0c0 also cleared the canary: 57.404 → 68.919. Nothing in this seed was rolled back. g0c1 cleared the accept bar and the canary too, and was still not promoted, because g0c0 gained more. The pointer moved once, from v0 to v1, after that canary returned.

The prose candidate is the budget story in one row. Same decisions as v0, 1,489,023 tokens against v0's 1,345,023, primary change 0, rejected. The memory edit that looked good against v0 (+13.91%) is harmful once v1 is active: the primary dips and time-budget misses degrade past `Y`. The shorter-action routing improves adherence and drives time-budget misses to 0, and is rejected because the primary move is +0.16%.

Develop-split labels moved with the promotion. Under-personalization went from 736 episodes to 19. Safety violations went from 73 to 0. Repeated low-energy actions went from 685 to 245. What is left, mostly repetition and some adherence misses, did not yield another edit that cleared the bar.

The chart of v0 and v1 on the report window is [`results/latest/report.html`](results/latest/report.html).

## Dashboard

The same committed run is published as a static page: [metrics dashboard](https://gonzaavery.github.io/self-improving-personalization-agent/). `make dashboard` reads `results/latest/metrics.json` and writes `site/`. A push to `main` builds that folder in GitHub Actions and deploys it to GitHub Pages. In the repository settings, Pages has to use GitHub Actions as the source before that deploy can succeed. The page states that owner §9 is not met, and links [decision D9](specs/decisions/2026-11-30.md). Decision [D14](specs/decisions/2026-12-04.md) records the publication.

![Report-window recovery, adherence, time-budget misses, and the note that owner §9 is not met](docs/dashboard.png)

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

make ci            # ruff, mypy, pytest
make test          # pytest, including a replay of the 80-user study
make eval          # Phase 1 baselines only, written to results/phase1
make improve       # four generations, written to results/latest
make dashboard     # static site from results/latest, written to site/
make serve         # http://127.0.0.1:8733
```

`make probe` prints the constant-action response surface.

Docker, without Postgres, runs the study:

```bash
docker build -t sipa .
docker run --rm -v "$PWD/results:/results" sipa improve --generations 4 --out /results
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
specs/decisions/                                     dated departures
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
src/sipa/dashboard/site.py                           static metrics page
src/sipa/study.py                                    Phase 1 then Phase 2
.github/workflows/pages.yml                          GitHub Pages deploy
results/latest/                                      the run this README quotes
docs/                                                decisions, budget, simulator, dashboard
```

## License

MIT. See [LICENSE](LICENSE).
