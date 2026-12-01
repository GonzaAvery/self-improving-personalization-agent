"""Memory record, ranking, and the in-process store. Spec §5.3.

Recall never returns a record whose day is greater than or equal to `before_day`.
`recency` and `hybrid` are ranked here so SQLite and Postgres share the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from sipa.memory.embedding import cosine, hashed_embedding


@dataclass
class MemoryRecord:
    user_id: str
    day: int
    action_id: str
    adhered: bool
    energy_next: int
    soreness_next: float
    sleep_hours_next: float
    text: str
    embedding: list[float] = field(default_factory=list)

    def ensure_embedding(self) -> None:
        if not self.embedding:
            self.embedding = hashed_embedding(self.text or _default_text(self))


def _default_text(record: MemoryRecord) -> str:
    return (
        f"day {record.day} action {record.action_id} adhered {int(record.adhered)} "
        f"energy {record.energy_next} soreness {record.soreness_next:.2f} "
        f"sleep {record.sleep_hours_next:.2f}"
    )


def rank_memories(
    records: list[MemoryRecord],
    *,
    query_text: str,
    mode: str,
    before_day: int,
    k: int,
) -> list[MemoryRecord]:
    """Shared ranker. Records from the current day or the future are ineligible."""
    eligible = [record for record in records if record.day < before_day]
    if k <= 0 or not eligible:
        return []
    if mode == "recency":
        eligible.sort(key=lambda record: (-record.day, record.action_id))
        return eligible[:k]
    query = hashed_embedding(query_text)

    def sort_key(record: MemoryRecord) -> tuple[float, int]:
        record.ensure_embedding()
        similarity = cosine(query, record.embedding)
        if mode == "similar":
            return (similarity, record.day)
        gap = max(0, before_day - 1 - record.day)
        recency = 1.0 / (1.0 + gap)
        return (0.5 * recency + 0.5 * similarity, record.day)

    eligible.sort(key=sort_key, reverse=True)
    return eligible[:k]


class MemoryStore(Protocol):
    def add(self, record: MemoryRecord) -> None:
        """Persist one episode."""

    def recall(
        self,
        user_id: str,
        query_text: str,
        *,
        k: int,
        before_day: int,
        mode: str,
    ) -> list[MemoryRecord]:
        """Return at most k records with day < before_day."""
        ...


class InMemoryStore:
    """Default rollout store. Same recall contract as SQLite and Postgres."""

    def __init__(self) -> None:
        self._rows: list[MemoryRecord] = []

    def add(self, record: MemoryRecord) -> None:
        record.ensure_embedding()
        self._rows.append(record)

    def recall(
        self,
        user_id: str,
        query_text: str,
        *,
        k: int,
        before_day: int,
        mode: str,
    ) -> list[MemoryRecord]:
        owned = [row for row in self._rows if row.user_id == user_id]
        return rank_memories(owned, query_text=query_text, mode=mode, before_day=before_day, k=k)

    def all_rows(self) -> list[MemoryRecord]:
        return list(self._rows)

    def clear(self) -> None:
        self._rows.clear()
