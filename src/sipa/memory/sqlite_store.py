"""SQLite episodic memory. Spec §5.3. Ranking is delegated to `rank_memories`."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from sipa.memory.store import MemoryRecord, rank_memories


class SQLiteMemoryStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                user_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                action_id TEXT NOT NULL,
                adhered INTEGER NOT NULL,
                energy_next INTEGER NOT NULL,
                soreness_next REAL NOT NULL,
                sleep_hours_next REAL NOT NULL,
                text TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def add(self, record: MemoryRecord) -> None:
        record.ensure_embedding()
        self._conn.execute(
            """
            INSERT INTO memories (
                user_id, day, action_id, adhered, energy_next,
                soreness_next, sleep_hours_next, text, embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.user_id,
                record.day,
                record.action_id,
                int(record.adhered),
                record.energy_next,
                record.soreness_next,
                record.sleep_hours_next,
                record.text,
                json.dumps(record.embedding),
            ),
        )
        self._conn.commit()

    def recall(
        self,
        user_id: str,
        query_text: str,
        *,
        k: int,
        before_day: int,
        mode: str,
    ) -> list[MemoryRecord]:
        cursor = self._conn.execute(
            """
            SELECT user_id, day, action_id, adhered, energy_next,
                   soreness_next, sleep_hours_next, text, embedding
            FROM memories
            WHERE user_id = ? AND day < ?
            """,
            (user_id, before_day),
        )
        records = [_row_to_record(row) for row in cursor.fetchall()]
        return rank_memories(records, query_text=query_text, mode=mode, before_day=before_day, k=k)

    def close(self) -> None:
        self._conn.close()


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return int(value)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def _row_to_record(row: tuple[object, ...]) -> MemoryRecord:
    embedding_raw = json.loads(str(row[8]))
    if not isinstance(embedding_raw, list):
        raise TypeError("embedding column was not a list")
    return MemoryRecord(
        user_id=str(row[0]),
        day=_as_int(row[1]),
        action_id=str(row[2]),
        adhered=bool(row[3]),
        energy_next=_as_int(row[4]),
        soreness_next=_as_float(row[5]),
        sleep_hours_next=_as_float(row[6]),
        text=str(row[7]),
        embedding=[_as_float(value) for value in embedding_raw],
    )
