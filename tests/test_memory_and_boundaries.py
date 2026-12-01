"""Memory recall and the import seal. Spec §5.3 and §3.3."""

from __future__ import annotations

import ast

from sipa.config import repo_root
from sipa.domain.metrics import is_repeat_failure
from sipa.memory.sqlite_store import SQLiteMemoryStore
from sipa.memory.store import InMemoryStore, MemoryRecord


def _record(day: int, action: str, energy: int = 4) -> MemoryRecord:
    return MemoryRecord(
        user_id="u0000",
        day=day,
        action_id=action,
        adhered=True,
        energy_next=energy,
        soreness_next=2.0,
        sleep_hours_next=7.0,
        text=f"{action} energy {energy} day {day}",
    )


def test_recall_never_returns_today_or_the_future() -> None:
    store = InMemoryStore()
    for day in range(6):
        store.add(_record(day, "easy_walk"))
    recalled = store.recall("u0000", "easy walk", k=10, before_day=4, mode="recency")
    assert recalled
    assert all(memory.day < 4 for memory in recalled)
    assert [memory.day for memory in recalled] == [3, 2, 1, 0]


def test_sqlite_matches_memory_on_recency_and_blocks_the_future() -> None:
    rows = [_record(0, "hiit", 1), _record(1, "sleep_extension", 4), _record(2, "hiit", 1)]
    memory = InMemoryStore()
    sqlite = SQLiteMemoryStore(":memory:")
    for row in rows:
        memory.add(row)
        sqlite.add(row)
    left = memory.recall("u0000", "hiit energy", k=2, before_day=2, mode="recency")
    right = sqlite.recall("u0000", "hiit energy", k=2, before_day=2, mode="recency")
    assert [(memory.day, memory.action_id) for memory in left] == [
        (memory.day, memory.action_id) for memory in right
    ]
    hybrid = sqlite.recall("u0000", "hiit low energy", k=2, before_day=2, mode="hybrid")
    assert all(memory.day < 2 for memory in hybrid)
    sqlite.close()


def test_repeat_failure_window_is_independent_of_policy_lookback() -> None:
    history = [(1, "hiit", 1), (2, "easy_walk", 4), (8, "hiit", 1)]
    assert is_repeat_failure("hiit", history=history, day=4, window=4) is True
    assert is_repeat_failure("hiit", history=history, day=8, window=4) is False
    assert is_repeat_failure("easy_walk", history=history, day=4, window=4) is False
    assert is_repeat_failure(None, history=history, day=4, window=4) is False


def test_agent_and_proposer_do_not_import_the_outcome_model() -> None:
    root = repo_root() / "src" / "sipa"
    sealed = [
        root / "agent",
        root / "llm",
        root / "domain",
        root / "improve" / "attribution.py",
        root / "improve" / "proposer.py",
    ]
    offenders: list[str] = []
    for entry in sealed:
        paths = [entry] if entry.is_file() else sorted(entry.rglob("*.py"))
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and "sipa.simulator" in node.module
                ):
                    offenders.append(f"{path}: {node.module}")
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "sipa.simulator" in alias.name:
                            offenders.append(f"{path}: {alias.name}")
    assert offenders == []
