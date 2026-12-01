from __future__ import annotations

from sipa.config import AppConfig, SplitBounds, load_config
from sipa.domain.safety import Observation


def tiny_config() -> AppConfig:
    cfg = load_config()
    return cfg.model_copy(
        update={
            "n_users": 8,
            "n_days": 16,
            "generations": 2,
            "splits": SplitBounds(
                develop=(0, 6),
                accept=(6, 10),
                canary=(10, 12),
                report=(12, 16),
            ),
        }
    )


def mild_observation() -> Observation:
    return Observation(
        user_id="u0001",
        day=3,
        sleep_hours=7.6,
        hrv_z=0.4,
        soreness=2.0,
        stress=2.5,
        load_ratio=0.9,
        protein_adherence=0.8,
        energy=4,
        injury=False,
        time_budget_min=45,
        goal="Hold my current fitness",
    )
