"""Run configuration. Spec §7. Secrets stay in the environment and out of dumps."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from sipa.errors import SipaError


class SplitBounds(BaseModel):
    develop: tuple[int, int]
    accept: tuple[int, int]
    canary: tuple[int, int]
    report: tuple[int, int]


class BudgetConfig(BaseModel):
    per_call_token_allowance: int = Field(ge=1)


class AcceptanceConfig(BaseModel):
    primary_min_relative_improvement: float = Field(ge=0)
    primary_relative_floor: float = Field(gt=0)
    secondary_max_relative_degradation: float = Field(ge=0)
    secondary_floors: dict[str, float]


class AppConfig(BaseModel):
    seed: int
    n_users: int = Field(ge=1)
    n_days: int = Field(ge=4)
    splits: SplitBounds
    budget: BudgetConfig
    acceptance: AcceptanceConfig
    generations: int = Field(ge=1)
    policy_path: str = "policies/v0.yaml"
    provider: str = "deterministic"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    memory_backend: str = "memory"

    def public_dict(self) -> dict[str, object]:
        """Serialized config safe to write into results. No credentials exist on this model."""
        return self.model_dump(mode="json")

    def content_hash(self) -> str:
        canonical = json.dumps(self.public_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(path: Path | None = None) -> AppConfig:
    config_path = path or default_config_path()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SipaError(f"{config_path} did not contain a mapping")
    cfg = AppConfig.model_validate(raw)
    _validate_splits(cfg)
    return cfg


def _validate_splits(cfg: AppConfig) -> None:
    """Splits are contiguous, disjoint, and cover `[0, n_days)`. Spec §10."""
    ordered = [
        ("develop", cfg.splits.develop),
        ("accept", cfg.splits.accept),
        ("canary", cfg.splits.canary),
        ("report", cfg.splits.report),
    ]
    cursor = 0
    for name, (start, end) in ordered:
        if start != cursor or end <= start:
            raise SipaError(
                f"split {name} must continue from {cursor} as a half-open interval, "
                f"got [{start}, {end})"
            )
        cursor = end
    if cursor != cfg.n_days:
        raise SipaError(f"splits cover [0, {cursor}) but n_days is {cfg.n_days}")


def openai_api_key() -> str | None:
    value = os.environ.get("SIPA_LLM_API_KEY")
    if value is None or value.strip() == "":
        return None
    return value


def database_url() -> str | None:
    value = os.environ.get("SIPA_DATABASE_URL")
    if value is None or value.strip() == "":
        return None
    return value
