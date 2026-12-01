"""Command line. Spec §7.

`eval` is Phase 1 and does not propose edits. `improve` runs the loop and then
scores the report split, which the loop does not read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sipa.agent.policy import load_policy
from sipa.config import database_url, load_config, repo_root
from sipa.dashboard.report import load_metrics, write_report
from sipa.dashboard.server import serve
from sipa.eval.splits import splits_from_config
from sipa.llm.factory import build_provider
from sipa.memory.embedding import hashed_embedding
from sipa.memory.store import MemoryRecord
from sipa.simulator.world import build_world, response_surface
from sipa.study import evaluate_baselines, run_study, write_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sipa", description="Self-improving recovery recommendations"
    )
    parser.add_argument("--config", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    eval_parser = sub.add_parser("eval", help="Phase 1 baselines on the report split")
    eval_parser.add_argument("--out", type=Path, default=Path("results/phase1"))

    improve = sub.add_parser("improve", help="Phase 2 loop, then the untouched report split")
    improve.add_argument("--generations", type=int, default=None)
    improve.add_argument("--out", type=Path, default=Path("results/latest"))
    improve.add_argument("--allow-paid", action="store_true")

    report = sub.add_parser("report", help="Render HTML from a metrics.json")
    report.add_argument("--in", dest="src", type=Path, default=Path("results/latest"))

    serve_parser = sub.add_parser("serve", help="Serve the HTML report locally")
    serve_parser.add_argument("--in", dest="src", type=Path, default=Path("results/latest"))
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8733)

    probe = sub.add_parser("probe", help="Print the constant-action response surface")
    probe.add_argument("--users", type=int, default=60)
    probe.add_argument("--days", type=int, default=18)

    sub.add_parser("memory-check", help="Insert two vectors and query pgvector")

    args = parser.parse_args(argv)
    try:
        if args.command == "eval":
            return _eval(args)
        if args.command == "improve":
            return _improve(args)
        if args.command == "report":
            return _report(args.src)
        if args.command == "serve":
            return _serve(args)
        if args.command == "probe":
            return _probe(args)
        if args.command == "memory-check":
            return _memory_check()
    except Exception as exc:
        print(f"sipa: {exc}", file=sys.stderr)
        return 1
    return 2


def _eval(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    provider = build_provider(
        cfg.provider, allow_paid=False, base_url=cfg.openai_base_url, model=cfg.openai_model
    )
    from sipa.simulator.world import build_world as build

    world = build(cfg.n_users, cfg.seed)
    policy = load_policy(_abs(cfg.policy_path))
    split = splits_from_config(cfg)["report"]
    phase1 = evaluate_baselines(cfg, world, policy, provider, split)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    phase1_json = {name: score.summary() for name, score in phase1.items()}
    (out / "phase1.json").write_text(
        json.dumps(phase1_json, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _print_table(phase1_json)
    print(f"wrote {out / 'phase1.json'}")
    return 0


def _improve(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    provider = build_provider(
        cfg.provider,
        allow_paid=bool(args.allow_paid),
        base_url=cfg.openai_base_url,
        model=cfg.openai_model,
    )
    artifacts = run_study(cfg, provider, generations=args.generations, with_improvement=True)
    path = write_study(artifacts, args.out, run_id="study")
    write_report(artifacts.document, args.out / "report.html")
    print((args.out / "summary.md").read_text(encoding="utf-8"))
    print(f"wrote {path}")
    return 0


def _report(src: Path) -> int:
    document = load_metrics(_metrics_path(src))
    dest = src / "report.html" if src.is_dir() else src.with_suffix(".html")
    write_report(document, dest)
    print(f"wrote {dest}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    serve(_metrics_path(args.src), args.host, args.port)
    return 0


def _probe(args: argparse.Namespace) -> int:
    cfg = load_config(None)
    world = build_world(args.users, cfg.seed)
    surface = response_surface(world, days=args.days)
    print(json.dumps(surface, indent=2, sort_keys=True))
    return 0


def _memory_check() -> int:
    dsn = database_url()
    if dsn is None:
        print("SIPA_DATABASE_URL is not set; skipping postgres memory check", file=sys.stderr)
        return 2
    from sipa.memory.pg_store import PostgresMemoryStore

    store = PostgresMemoryStore(dsn)
    try:
        store.clear()
        left = hashed_embedding("sleep extension low energy")
        right = hashed_embedding("hard intervals high fatigue")
        store.add(_record("sleep_extension", left))
        store.add(_record("hiit", right))
        nearest = store.nearest(left)
    finally:
        store.close()
    if nearest != "sleep_extension":
        print(f"expected sleep_extension to be nearest, got {nearest}", file=sys.stderr)
        return 1
    print("pgvector nearest-neighbor check passed")
    return 0


def _record(action_id: str, embedding: list[float]) -> MemoryRecord:
    return MemoryRecord(
        user_id="u0000",
        day=0,
        action_id=action_id,
        adhered=True,
        energy_next=3,
        soreness_next=2.0,
        sleep_hours_next=7.0,
        text=action_id,
        embedding=embedding,
    )


def _metrics_path(src: Path) -> Path:
    if src.is_dir():
        return src / "metrics.json"
    return src


def _abs(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return repo_root() / candidate


def _print_table(arms: Mapping[str, Any]) -> None:
    print(f"{'arm':<20} {'recovery':>10} {'safety':>8} {'tokens':>10} {'cap':>10}")
    for name, arm in arms.items():
        if not isinstance(arm, dict):
            continue
        metrics = arm.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        print(
            f"{name:<20} {float(metrics['mean_recovery_score']):>10.3f} "
            f"{float(metrics['safety_violation_rate']):>8.3f} "
            f"{int(arm['tokens_charged']):>10} {int(arm['budget_cap']):>10}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
