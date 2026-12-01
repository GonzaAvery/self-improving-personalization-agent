"""PostgreSQL + pgvector memory. Spec §5.3 and §7.

Ranking for `recency` and `hybrid` still goes through `rank_memories`, so a
recall matches SQLite. The `vector(64)` column and the `<=>` operator are used
by `nearest`, which `sipa memory-check` calls to prove the extension is live.

This module imports psycopg only when constructed. The core install does not
depend on it.
"""

from __future__ import annotations

from typing import Any

from sipa.errors import SipaError
from sipa.memory.embedding import DIMS
from sipa.memory.store import MemoryRecord, rank_memories


class PostgresMemoryStore:
    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SipaError(
                "psycopg is not installed. Install the postgres extra: pip install 'sipa[postgres]'"
            ) from exc
        self._psycopg = psycopg
        self._conn = psycopg.connect(dsn)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS memories (
                    id BIGSERIAL PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    day INTEGER NOT NULL,
                    action_id TEXT NOT NULL,
                    adhered BOOLEAN NOT NULL,
                    energy_next INTEGER NOT NULL,
                    soreness_next DOUBLE PRECISION NOT NULL,
                    sleep_hours_next DOUBLE PRECISION NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector({DIMS}) NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS memories_embedding_idx
                ON memories USING hnsw (embedding vector_cosine_ops)
                """
            )
        self._conn.commit()

    def add(self, record: MemoryRecord) -> None:
        record.ensure_embedding()
        if len(record.embedding) != DIMS:
            raise SipaError(f"embedding dim {len(record.embedding)} != {DIMS}")
        literal = _vector_literal(record.embedding)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories (
                    user_id, day, action_id, adhered, energy_next,
                    soreness_next, sleep_hours_next, text, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                (
                    record.user_id,
                    record.day,
                    record.action_id,
                    record.adhered,
                    record.energy_next,
                    record.soreness_next,
                    record.sleep_hours_next,
                    record.text,
                    literal,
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
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT user_id, day, action_id, adhered, energy_next,
                       soreness_next, sleep_hours_next, text, embedding::text
                FROM memories
                WHERE user_id = %s AND day < %s
                """,
                (user_id, before_day),
            )
            rows = cur.fetchall()
        records = [_from_row(row) for row in rows]
        return rank_memories(records, query_text=query_text, mode=mode, before_day=before_day, k=k)

    def nearest(self, embedding: list[float]) -> str | None:
        """Return the action id of the nearest stored vector under cosine distance."""
        literal = _vector_literal(embedding)
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT action_id
                FROM memories
                ORDER BY embedding <=> %s::vector
                LIMIT 1
                """,
                (literal,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return str(row[0])

    def clear(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM memories")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


def _parse_vector(text: str) -> list[float]:
    stripped = text.strip().lstrip("[").rstrip("]")
    if stripped == "":
        return []
    return [float(part) for part in stripped.split(",")]


def _from_row(row: tuple[Any, ...]) -> MemoryRecord:
    return MemoryRecord(
        user_id=str(row[0]),
        day=int(row[1]),
        action_id=str(row[2]),
        adhered=bool(row[3]),
        energy_next=int(row[4]),
        soreness_next=float(row[5]),
        sleep_hours_next=float(row[6]),
        text=str(row[7]),
        embedding=_parse_vector(str(row[8])),
    )
