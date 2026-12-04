"""The static site is a view of the committed study, not a second set of numbers."""

from __future__ import annotations

import json
from pathlib import Path

from sipa.config import repo_root
from sipa.dashboard.site import render_site, write_site


def test_generator_runs_on_committed_results(tmp_path: Path) -> None:
    src = repo_root() / "results" / "latest" / "metrics.json"
    raw = src.read_text(encoding="utf-8")
    document = json.loads(raw)
    dest = write_site(document, tmp_path / "site")
    page = dest.read_text(encoding="utf-8")
    assert src.read_text(encoding="utf-8") == raw
    assert dest.name == "index.html"

    changes = document["changes"]
    accepted = sum(1 for row in changes if row["decision"] == "accepted")
    generations = len({row["generation"] for row in changes})
    assert accepted < 5
    assert "Owner specification §9 is not met." in page
    assert f"{generations} generations, {accepted} accepted" in page
    assert "2026-11-30.md#d9-success-criterion-of-five-improving-cycles" in page
    assert "2026-12-04.md#d14-a-public-dashboard-of-the-committed-study" in page

    for row in changes:
        assert row["candidate_id"] in page
        assert row["description"] in page
        assert row["decision"] in page
        for reason in row["reasons"]:
            assert reason in page

    report = document["report"]
    for name in ("v0", "v1", "no_recommendation", "rule_coach"):
        metrics = report[name]["metrics"]
        assert f"{metrics['mean_recovery_score']:.3f}" in page
        assert f"{metrics['adherence_rate'] * 100:.1f}%" in page
        assert f"{metrics['constraint_miss_rate'] * 100:.1f}%" in page

    canary = changes[0]["canary_metrics_candidate"]["mean_recovery_score"]
    assert f"{canary:.3f}" in page
    assert "Canary was not scored." in page
    assert "Accept split was not scored." in page
    assert "<script" not in page.lower()
    assert "api.openai.com" not in page
    assert f"{document['report_budget_cap']:,}" in page


def test_rolled_back_candidate_keeps_its_canary_reason() -> None:
    incumbent = {
        "mean_recovery_score": 50.0,
        "adherence_rate": 0.5,
        "constraint_miss_rate": 0.1,
        "n_scored": 4,
    }
    candidate = {
        "mean_recovery_score": 60.0,
        "adherence_rate": 0.6,
        "constraint_miss_rate": 0.1,
        "n_scored": 4,
    }
    canary_candidate = {
        "mean_recovery_score": 40.0,
        "adherence_rate": 0.4,
        "constraint_miss_rate": 0.2,
        "n_scored": 2,
    }
    page = render_site(
        {
            "seed": 1,
            "changes": [
                {
                    "generation": 0,
                    "candidate_id": "g0c0",
                    "description": "A change that failed the canary.",
                    "decision": "rolled_back",
                    "reasons": ["canary_primary_regressed:-0.030000"],
                    "intent": "repair",
                    "change_type": "routing",
                    "parent_version": "v0",
                    "primary_relative": 0.05,
                    "budget_cap": 10,
                    "tokens_incumbent": 4,
                    "tokens_candidate": 4,
                    "metrics_incumbent": incumbent,
                    "metrics_candidate": candidate,
                    "canary_metrics_incumbent": incumbent,
                    "canary_metrics_candidate": canary_candidate,
                }
            ],
            "report": {},
            "primary_series": [],
        }
    )
    assert "Rolled back" in page
    assert "canary_primary_regressed:-0.030000" in page
    assert "40.000" in page
    assert "Owner specification §9 is not met." in page
