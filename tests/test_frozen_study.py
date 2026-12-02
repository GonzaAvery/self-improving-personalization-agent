"""The committed study is what this code produces. Spec §7."""

from __future__ import annotations

import json
from contextlib import redirect_stdout
from io import StringIO

from sipa.agent.policy import load_policy
from sipa.config import load_config, repo_root
from sipa.llm.deterministic import DeterministicProvider
from sipa.study import run_study


def test_committed_study_matches_this_code() -> None:
    path = repo_root() / "results" / "latest" / "metrics.json"
    committed = json.loads(path.read_text(encoding="utf-8"))
    cfg = load_config()
    policy = load_policy(repo_root() / "policies" / "v0.yaml")
    assert committed["config_hash"] == cfg.content_hash()
    assert committed["v0_hash"] == policy.content_hash()
    assert committed["seed"] == cfg.seed
    with redirect_stdout(StringIO()):
        fresh = run_study(cfg, DeterministicProvider(), generations=cfg.generations).document

    def canon(document: object) -> str:
        return json.dumps(document, sort_keys=True, separators=(",", ":"))

    assert canon(fresh["changes"]) == canon(committed["changes"])
    assert canon(fresh["primary_series"]) == canon(committed["primary_series"])
    for name, arm in fresh["report"].items():
        assert canon(arm["metrics"]) == canon(committed["report"][name]["metrics"])
        assert arm["tokens_charged"] == committed["report"][name]["tokens_charged"]
        assert arm["budget_cap"] == committed["report"][name]["budget_cap"]
    summary = (repo_root() / "results" / "latest" / "summary.md").read_text(encoding="utf-8")
    assert committed["final_active"] in summary
    assert str(committed["report_budget_cap"]) in summary
