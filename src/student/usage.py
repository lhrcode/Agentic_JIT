"""Exclusive component usage, with physical and independent-deployment costs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


def validate_rate(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("compute_cost_per_hour must be finite and nonnegative")
    return float(value)


@dataclass(frozen=True)
class UsageRecord:
    operation: str
    items: int
    wall_ms: float
    compute_ms: float
    deployment_compute_ms: float
    computed_items: int = 0
    cache_hits: int = 0
    cost: float = 0.0
    deployment_cost: float = 0.0
    model_version: str | None = None
    overhead_ms: float = 0.0
    deployment_overhead_ms: float = 0.0
    setup_ms: float = 0.0
    deployment_setup_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def usage_record(operation: str, items: int, wall_ms: float, compute_ms: float,
                 deployment_compute_ms: float, *, rate: float = 0.0,
                 computed_items: int = 0, cache_hits: int = 0,
                 model_version: str | None = None, overhead_ms: float = 0.0,
                 deployment_overhead_ms: float | None = None, setup_ms: float = 0.0,
                 deployment_setup_ms: float | None = None) -> UsageRecord:
    deployment_overhead_ms = overhead_ms if deployment_overhead_ms is None else deployment_overhead_ms
    deployment_setup_ms = setup_ms if deployment_setup_ms is None else deployment_setup_ms
    return UsageRecord(operation, items, wall_ms, compute_ms, deployment_compute_ms,
                       computed_items, cache_hits, (compute_ms + overhead_ms + setup_ms) * rate / 3_600_000,
                       (deployment_compute_ms + deployment_overhead_ms + deployment_setup_ms) * rate / 3_600_000,
                       model_version, overhead_ms, deployment_overhead_ms, setup_ms, deployment_setup_ms)
