"""Phase 1 evaluation and the Phase 2 study. Spec §5 and §6.

`evaluate_baselines` does not call the proposer. `run_study` calls it only
after the Phase 1 arms have been scored on the report split.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sipa.agent.policy import Policy, dump_policy, load_policy
from sipa.config import AppConfig, repo_root
from sipa.domain.metrics import PRIMARY_METRIC
from sipa.eval.baselines import AlwaysRest, NoRecommendation, Popular, RandomArm, RuleCoach
from sipa.eval.budget import budget_cap, require_equal_caps
from sipa.eval.harness import ArmScore, evaluate_baseline, evaluate_policy
from sipa.eval.splits import Split, splits_from_config
from sipa.improve.loop import ImprovementRun, run_improvement
from sipa.llm.provider import LLMProvider
from sipa.simulator.world import World, build_world, response_surface
from sipa.tracking.log import ExperimentLog


@dataclass
class StudyArtifacts:
    world: World
    phase1: dict[str, ArmScore]
    improvement: ImprovementRun | None
    report: dict[str, ArmScore]
    document: dict[str, Any]


def _cap(cfg: AppConfig, split: Split) -> int:
    return budget_cap(cfg.n_users, split.end, cfg.budget.per_call_token_allowance)


def _policy_path(cfg: AppConfig) -> Path:
    path = Path(cfg.policy_path)
    if not path.is_absolute():
        path = repo_root() / path
    return path


def evaluate_baselines(
    cfg: AppConfig,
    world: World,
    policy: Policy,
    provider: LLMProvider,
    split: Split,
) -> dict[str, ArmScore]:
    """Phase 1 arms, one shared cap. Spec §5.5 and §8."""
    cap = _cap(cfg, split)
    arms: dict[str, ArmScore] = {
        "no_recommendation": evaluate_baseline(
            world, "no_recommendation", NoRecommendation().choose, split, cap
        ),
        "random": evaluate_baseline(world, "random", RandomArm(cfg.seed).choose, split, cap),
        "popular": evaluate_baseline(world, "popular", Popular().choose, split, cap),
        "always_rest": evaluate_baseline(world, "always_rest", AlwaysRest().choose, split, cap),
        "rule_coach": evaluate_baseline(world, "rule_coach", RuleCoach().choose, split, cap),
        # Owner §6.3: static prompt, and the single-model arm at this same cap.
        "static_v0": evaluate_policy(world, policy, provider, split, cap),
        # Owner §6.3: majority vote / self-consistency, same cap, every sample charged.
        "self_consistency": evaluate_policy(
            world, policy, provider, split, cap, votes=3, arm="self_consistency"
        ),
    }
    require_equal_caps(*(score.budget_cap for score in arms.values()))
    ids = {tuple(score.episode_ids) for score in arms.values()}
    if len(ids) != 1:
        raise RuntimeError("phase 1 arms did not score the same episodes")
    return arms


def run_study(
    cfg: AppConfig,
    provider: LLMProvider,
    *,
    generations: int | None = None,
    with_improvement: bool = True,
) -> StudyArtifacts:
    print(
        f"study seed={cfg.seed} users={cfg.n_users} days={cfg.n_days} "
        f"generations={cfg.generations if generations is None else generations}",
        flush=True,
    )
    world = build_world(cfg.n_users, cfg.seed)
    policy = load_policy(_policy_path(cfg))
    splits = splits_from_config(cfg)
    print("phase 1: baselines on the report split", flush=True)
    phase1 = evaluate_baselines(cfg, world, policy, provider, splits["report"])
    improvement: ImprovementRun | None = None
    versions: list[Policy] = [policy]
    if with_improvement:
        improvement = run_improvement(cfg, world, policy, provider, generations=generations)
        versions = improvement.versions
    report: dict[str, ArmScore] = dict(phase1)
    report["v0"] = report.pop("static_v0")
    for version in versions:
        if version.version == policy.version:
            continue
        report[version.version] = evaluate_policy(
            world, version, provider, splits["report"], _cap(cfg, splits["report"])
        )
    require_equal_caps(*(score.budget_cap for score in report.values()))
    document = _document(cfg, policy, phase1, improvement, report, world)
    return StudyArtifacts(
        world=world,
        phase1=phase1,
        improvement=improvement,
        report=report,
        document=document,
    )


def write_study(artifacts: StudyArtifacts, out_dir: Path, *, run_id: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    document = artifacts.document
    (out_dir / "metrics.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log = ExperimentLog(out_dir / "experiment.sqlite")
    try:
        log.start_run(run_id, document["config"])
        for change in document["changes"]:
            log.add_decision(run_id, change)
        for name, arm in document["report"].items():
            log.add_metrics(
                run_id,
                arm=name,
                split="report",
                policy_version=str(arm["policy_version"]),
                budget_cap=int(arm["budget_cap"]),
                tokens_charged=int(arm["tokens_charged"]),
                metrics={key: float(metric) for key, metric in arm["metrics"].items()},
            )
    finally:
        log.close()
    changes_path = out_dir / "changelog.jsonl"
    with changes_path.open("w", encoding="utf-8") as changelog:
        for change in document["changes"]:
            changelog.write(json.dumps(change, sort_keys=True) + "\n")
    policy_dir = out_dir / "policies"
    policy_dir.mkdir(exist_ok=True)
    if artifacts.improvement is not None:
        for version in artifacts.improvement.versions:
            (policy_dir / f"{version.version}.yaml").write_text(
                dump_policy(version), encoding="utf-8"
            )
    summary = render_summary(document)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    surface = response_surface(artifacts.world, days=18)
    (out_dir / "response_surface.json").write_text(
        json.dumps(surface, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out_dir / "metrics.json"


def render_summary(document: dict[str, Any]) -> str:
    """Markdown table of the report split. Numbers come from the run, not from a template."""
    none_score = float(document["report"]["no_recommendation"]["metrics"][PRIMARY_METRIC])
    lines = [
        "# Study summary",
        "",
        "Synthetic simulator only. These are not production or clinical outcomes.",
        "",
        f"- Seed: `{document['seed']}`",
        f"- Config hash: `{document['config_hash']}`",
        f"- v0 hash: `{document['v0_hash']}`",
        f"- Final active policy: `{document['final_active']}`",
        f"- Report-split token cap (every arm): `{document['report_budget_cap']}`",
        "",
        "## Report split",
        "",
        "| Arm | Mean recovery | Delta vs none | Safety violations | Adherence | Tokens charged |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, arm in document["report"].items():
        metrics = arm["metrics"]
        score = float(metrics[PRIMARY_METRIC])
        delta = score - none_score
        safety = float(metrics["safety_violation_rate"])
        adherence = float(metrics["adherence_rate"])
        tokens = arm["tokens_charged"]
        lines.append(
            f"| {name} | {score:.3f} | {delta:+.3f} | {safety:.3f} | {adherence:.3f} | {tokens} |"
        )
    lines.extend(["", "## Decisions", ""])
    if not document["changes"]:
        lines.append("No improvement loop in this run.")
    else:
        lines.append(
            "| Generation | Candidate | Intent | Type | Decision | Primary change | Reasons |"
        )
        lines.append("| ---: | --- | --- | --- | --- | ---: | --- |")
        for change in document["changes"]:
            reasons = "; ".join(change["reasons"])
            if "no_novel_candidate" in change["reasons"]:
                relative_cell = "n/a"
            else:
                relative_cell = f"{float(change['primary_relative']):+.4f}"
            lines.append(
                f"| {change['generation']} | {change['candidate_id']} | {change['intent']} | "
                f"{change['change_type']} | {change['decision']} | {relative_cell} | {reasons} |"
            )
    notes = document.get("degradation")
    if isinstance(notes, dict):
        lines.extend(
            [
                "",
                "## Degradation",
                "",
                f"- Generations: `{notes['generations']}`",
                f"- Accepted changes: `{notes['accepted']}`",
                f"- Accepted changes whose primary fell: `{notes['accepted_with_primary_drop']}`",
                "- Scored candidates whose primary fell: "
                f"`{notes['candidates_with_primary_drop']}` of `{notes['scored_candidates']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Failure labels",
            "",
            "- Initial develop split: `"
            + json.dumps(document["initial_failure_counts"], sort_keys=True)
            + "`",
            "- Final develop split: `"
            + json.dumps(document["final_failure_counts"], sort_keys=True)
            + "`",
            "",
        ]
    )
    return "\n".join(lines)


def _degradation(changes: list[dict[str, Any]]) -> dict[str, int]:
    """Owner §6.2 degradation rate, computed from the change log. Not a new experiment."""
    scored = [change for change in changes if "no_novel_candidate" not in change["reasons"]]
    accepted = [change for change in changes if change["decision"] == "accepted"]
    return {
        "generations": len({int(change["generation"]) for change in changes}),
        "scored_candidates": len(scored),
        "candidates_with_primary_drop": sum(
            1 for change in scored if float(change["primary_relative"]) < 0
        ),
        "accepted": len(accepted),
        "accepted_with_primary_drop": sum(
            1 for change in accepted if float(change["primary_relative"]) < 0
        ),
    }


def _document(
    cfg: AppConfig,
    policy: Policy,
    phase1: dict[str, ArmScore],
    improvement: ImprovementRun | None,
    report: dict[str, ArmScore],
    world: World,
) -> dict[str, Any]:
    del phase1
    none_score = report["no_recommendation"].metrics[PRIMARY_METRIC]
    ordered_report: dict[str, Any] = {}
    for name, score in report.items():
        entry = score.summary()
        entry["recovery_delta_vs_none"] = score.metrics[PRIMARY_METRIC] - none_score
        ordered_report[name] = entry
    changes = [] if improvement is None else [change.as_dict() for change in improvement.changes]
    series = []
    for score in report.values():
        if score.arm.startswith("policy:"):
            series.append(
                {
                    "version": score.policy_version,
                    "mean_recovery_score": score.metrics[PRIMARY_METRIC],
                    "recovery_delta_vs_none": score.metrics[PRIMARY_METRIC] - none_score,
                    "safety_violation_rate": score.metrics["safety_violation_rate"],
                    "tokens_charged": score.tokens_charged,
                    "budget_cap": score.budget_cap,
                }
            )
    return {
        "seed": cfg.seed,
        "n_users": cfg.n_users,
        "n_days": cfg.n_days,
        "config_hash": cfg.content_hash(),
        "v0_hash": policy.content_hash(),
        "config": cfg.public_dict(),
        "final_active": policy.version if improvement is None else improvement.active.version,
        "type_counts": world.type_counts(),
        "report_budget_cap": next(iter(report.values())).budget_cap,
        "degradation": _degradation(changes),
        "report": ordered_report,
        "changes": changes,
        "initial_failure_counts": {} if improvement is None else improvement.initial_failure_counts,
        "final_failure_counts": {} if improvement is None else improvement.final_failure_counts,
        "primary_series": series,
        "primary_metric": PRIMARY_METRIC,
    }
