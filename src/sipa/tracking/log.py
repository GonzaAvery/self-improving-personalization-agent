"""SQLite experiment log plus a JSON snapshot. Spec §5.2 and §6.5.

The API key is not a field on the config that this module receives. Callers
pass `AppConfig.public_dict()`, which has no credential slot.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class ExperimentLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                config_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                generation INTEGER NOT NULL,
                candidate_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metric_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                arm TEXT NOT NULL,
                split TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                budget_cap INTEGER NOT NULL,
                tokens_charged INTEGER NOT NULL,
                metrics_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def start_run(self, run_id: str, config: dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, created_at, config_json) VALUES (?, ?, ?)",
            (run_id, datetime.now(UTC).isoformat(), json.dumps(config, sort_keys=True)),
        )
        self._conn.commit()

    def add_decision(self, run_id: str, payload: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO decisions (run_id, generation, candidate_id, decision, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                run_id,
                int(payload["generation"]),
                str(payload["candidate_id"]),
                str(payload["decision"]),
                json.dumps(payload, sort_keys=True),
            ),
        )
        self._conn.commit()

    def add_metrics(
        self,
        run_id: str,
        *,
        arm: str,
        split: str,
        policy_version: str,
        budget_cap: int,
        tokens_charged: int,
        metrics: dict[str, float],
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO metric_snapshots (
                run_id, arm, split, policy_version, budget_cap, tokens_charged, metrics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                arm,
                split,
                policy_version,
                budget_cap,
                tokens_charged,
                json.dumps(metrics, sort_keys=True),
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
