"""Temporal splits. Spec §10."""

from __future__ import annotations

from dataclasses import dataclass

from sipa.config import AppConfig


@dataclass(frozen=True)
class Split:
    name: str
    start: int
    end: int

    def contains(self, day: int) -> bool:
        return self.start <= day < self.end

    @property
    def scored_days(self) -> int:
        return self.end - self.start


def splits_from_config(cfg: AppConfig) -> dict[str, Split]:
    raw = {
        "develop": cfg.splits.develop,
        "accept": cfg.splits.accept,
        "canary": cfg.splits.canary,
        "report": cfg.splits.report,
    }
    return {name: Split(name, start, end) for name, (start, end) in raw.items()}
