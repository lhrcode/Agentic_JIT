"""Teacher query allocation without access to labels or future feedback.

`Selection` is a B-owned interim record. When A lands `src/contracts.py`, import
the shared Selection type there after the M0 interface review. The public policy
signature already matches the project specification.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Hashable, Literal, Protocol, Sequence


class PredictionLike(Protocol):
    id: Hashable
    confidence: float


@dataclass(frozen=True)
class Selection:
    id: Hashable
    reason: Literal["fallback", "audit", "random"]


def _validated(predictions: Sequence[PredictionLike], query_budget: int,
               expected_batch_size: int | None) -> list[PredictionLike]:
    items = list(predictions)
    if expected_batch_size is not None and len(items) != expected_batch_size:
        raise ValueError(f"expected a full batch of {expected_batch_size}, got {len(items)}")
    if type(query_budget) is not int or not 0 < query_budget <= len(items):
        raise ValueError("query_budget must be an integer between 1 and batch size")
    ids = [item.id for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("prediction IDs must be unique within a batch")
    if len({type(sample_id) for sample_id in ids}) != 1:
        raise ValueError("all prediction IDs must have the same sortable type")
    try:
        sorted(ids)
    except TypeError as exc:
        raise ValueError("prediction IDs must be sortable") from exc
    for item in items:
        confidence = item.confidence
        if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError(f"invalid confidence for prediction {item.id!r}")
    return items


def _validate_audit_count(audit_count: int, query_budget: int, allowed: bool) -> None:
    if type(audit_count) is not int or audit_count < 0 or audit_count > query_budget:
        raise ValueError("audit_count must be an integer from 0 to query_budget")
    if not allowed and audit_count:
        raise ValueError("this policy does not use audit_count")


class ConfidencePolicy:
    """Query the least-confident predictions, breaking ties by stable ID."""

    def __init__(self, expected_batch_size: int | None = None):
        self.expected_batch_size = expected_batch_size

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        _validate_audit_count(audit_count, query_budget, allowed=False)
        items = _validated(predictions, query_budget, self.expected_batch_size)
        least_confident = sorted(items, key=lambda item: (item.confidence, item.id))[:query_budget]
        return [Selection(item.id, "fallback") for item in least_confident]


class UniformRandomPolicy:
    """Query uniformly from the entire batch, without replacement."""

    def __init__(self, expected_batch_size: int | None = None):
        self.expected_batch_size = expected_batch_size

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        _validate_audit_count(audit_count, query_budget, allowed=False)
        items = _validated(predictions, query_budget, self.expected_batch_size)
        # Sort before sampling so input order cannot alter a paired-seed run.
        sampled = random.Random(seed).sample(sorted(items, key=lambda item: item.id), query_budget)
        return [Selection(item.id, "random") for item in sorted(sampled, key=lambda item: item.id)]


class MixedAuditPolicy:
    """Replace part of the low-confidence budget with audits outside its top-k set."""

    def __init__(self, expected_batch_size: int | None = None):
        self.expected_batch_size = expected_batch_size

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        _validate_audit_count(audit_count, query_budget, allowed=True)
        items = _validated(predictions, query_budget, self.expected_batch_size)
        if audit_count == 0:
            return ConfidencePolicy(self.expected_batch_size).select(items, query_budget, 0, seed)
        ranked = sorted(items, key=lambda item: (item.confidence, item.id))
        reference_low_confidence = ranked[:query_budget]
        candidates = ranked[query_budget:]
        if len(candidates) < audit_count:
            raise ValueError("not enough audit candidates outside the confidence-only query set")
        fallback = reference_low_confidence[:query_budget - audit_count]
        audits = random.Random(seed).sample(sorted(candidates, key=lambda item: item.id), audit_count)
        selected = ([Selection(item.id, "fallback") for item in fallback]
                    + [Selection(item.id, "audit") for item in sorted(audits, key=lambda item: item.id)])
        assert len(selected) == query_budget and len({choice.id for choice in selected}) == query_budget
        return selected
