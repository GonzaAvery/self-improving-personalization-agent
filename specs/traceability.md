# Traceability

Owner specification: `specs/v1.0-self-improving-personalization-agent.docx` and `specs/v1.0-owner.md`.

Implementation contract: `specs/v1.0-self-improving-personalization-agent.md`.

Departures: `specs/decisions/2026-11-30.md` and `specs/decisions/2026-12-04.md`.

| Spec | Module | Test |
| --- | --- | --- |
| §3 Domain, outcome model | `sipa/simulator/` | `tests/test_simulator.py` |
| §3.1 Latent type stays hidden | `sipa/agent/prompt.py`, `sipa/domain/safety.py` | `tests/test_agent_and_loop.py`, `tests/test_memory_and_boundaries.py` |
| §4 Metrics | `sipa/domain/metrics.py` | `tests/test_simulator.py`, `tests/test_agent_and_loop.py` |
| §4.3 Safety rules | `sipa/domain/safety.py` | used by the harness and the rule baseline |
| §4.4 Acceptance inequality | `sipa/eval/acceptance.py` | `test_acceptance_threshold_and_secondary_guardrail` |
| §5.1 Static-prompt agent | `sipa/agent/`, `policies/v0.yaml` | `test_v0_mild_day_selects_hiit`, `test_prompt_is_the_control_surface` |
| §5.2 Outcome tracking | `sipa/tracking/log.py`, `sipa/study.py` | the committed `results/latest/` |
| §5.3 Memory | `sipa/memory/` | `tests/test_memory_and_boundaries.py` |
| §5.5 Baselines, including owner §6.3 self-consistency | `sipa/eval/harness.py`, `sipa/study.py` | `test_self_consistency_uses_the_same_cap_and_charges_every_sample` |
| §6 Improvement loop | `sipa/improve/` | `tests/test_agent_and_loop.py`, `tests/test_frozen_study.py` |
| §6.4 Rollback | `sipa/improve/loop.py` | `test_failed_canary_does_not_become_the_selection` |
| §8 Equal-budget contract | `sipa/eval/budget.py`, `sipa/eval/harness.py` | `tests/test_budget.py` |
| §9 Providers | `sipa/llm/` | `test_hosted_provider_is_refused_without_allow_paid`, `test_prompt_is_the_control_surface` |
| Owner §9 Five improving cycles | [`specs/decisions/2026-12-04.md`](decisions/2026-12-04.md) (D15) | `tests/test_frozen_study.py` replays the committed run |
| Exploration budget and safety | `sipa/agent/explore.py`, `sipa/agent/decide.py` | `test_exploration_is_deterministic_and_stays_safe` |
| §10 Held-out splits | `sipa/config.py`, `sipa/eval/splits.py` | `load_config` refuses a broken cut; the frozen study uses the default cut |
| §7 CI and packaging | `Makefile`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | `make ci` |

`tests/test_frozen_study.py` re-runs the 80-user study and checks it against `results/latest/metrics.json`.
