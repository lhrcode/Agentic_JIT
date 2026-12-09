"""Teacher query allocation without access to labels or future feedback.

Selections use the shared contract maintained with the runtime adapters.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Hashable, Protocol, Sequence

from src.contracts import Selection


class PredictionLike(Protocol):
    id: Hashable
    confidence: float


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


class ConservedAuditBudgetPolicy:
    """Redistribute a fixed *stream total* using earlier random-audit feedback.

    The current quota moves with the ratio of recent to cumulative audit
    disagreement. Feasibility bounds reserve enough queries for future audits
    and guarantee that the exact stream budget is spent by the final batch.
    Each audit is sampled outside the current low-confidence fallback set.
    Teacher disagreement is only a proxy for true error; this is an exploratory
    allocation rule, not a calibrated risk guarantee.
    """

    allow_under_budget = True

    def __init__(self, expected_batch_size: int, *, batches: int,
                 stream_budget: int, recent_window: int = 3):
        if (type(expected_batch_size) is not int or expected_batch_size < 2 or
                type(batches) is not int or batches < 1 or
                type(stream_budget) is not int or stream_budget < batches or
                type(recent_window) is not int or recent_window < 1):
            raise ValueError("invalid conserved-budget settings")
        self.expected_batch_size = expected_batch_size
        self.batches = batches
        self.stream_budget = stream_budget
        self.recent_window = recent_window
        self.audit_history: list[tuple[int, int]] = []
        self.spent = 0
        self.trace: list[dict] = []

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        items = _validated(predictions, query_budget, self.expected_batch_size)
        _validate_audit_count(audit_count, query_budget, allowed=True)
        if audit_count < 1 or len(self.trace) >= self.batches:
            raise ValueError("conserved budget needs audits and an unprocessed batch")
        if len(self.audit_history) != len(self.trace):
            raise ValueError("the previous batch's audit feedback is missing")
        remaining_batches = self.batches - len(self.trace)
        remaining_budget = self.stream_budget - self.spent
        minimum = max(audit_count, remaining_budget - query_budget * (remaining_batches - 1))
        maximum = min(query_budget, remaining_budget - audit_count * (remaining_batches - 1))
        if minimum > maximum:
            raise ValueError("stream budget cannot fit the per-batch cap and audit reserve")
        planned = remaining_budget / remaining_batches
        recent_errors = sum(errors for errors, _ in self.audit_history[-self.recent_window:])
        recent_count = sum(count for _, count in self.audit_history[-self.recent_window:])
        all_errors = sum(errors for errors, _ in self.audit_history)
        all_count = sum(count for _, count in self.audit_history)
        # Shared Beta(1,3) shrinkage keeps the ratio finite with sparse audits.
        recent_rate = (1 + recent_errors) / (4 + recent_count)
        baseline_rate = (1 + all_errors) / (4 + all_count)
        pressure = min(1.5, max(0.5, recent_rate / baseline_rate))
        quota = min(max(round(planned * pressure), minimum), maximum)
        selected = MixedAuditPolicy(self.expected_batch_size).select(
            items, quota, audit_count, seed)
        self.trace.append({"batch": len(self.trace) + 1, "planned_average": planned,
                           "recent_disagreement": recent_rate,
                           "cumulative_disagreement": baseline_rate,
                           "pressure": pressure, "query_count": quota,
                           "audit_count": audit_count,
                           "remaining_before_batch": remaining_budget})
        self.spent += quota
        return selected

    def observe(self, predictions, selections, teacher_results) -> None:
        if not self.trace or len(self.audit_history) != len(self.trace) - 1:
            raise ValueError("select must precede audit observation")
        by_id = {prediction.id: prediction for prediction in predictions}
        audited = [choice for choice in selections if choice.reason == "audit"]
        if (len(audited) != self.trace[-1]["audit_count"] or
                any(choice.id not in by_id or choice.id not in teacher_results
                    for choice in audited)):
            raise ValueError("missing random-audit teacher results")
        errors = sum(by_id[choice.id].label != teacher_results[choice.id].teacher_label
                     for choice in audited)
        self.audit_history.append((errors, len(audited)))
        self.trace[-1]["audit_disagreements"] = errors


class ThresholdCapPolicy:
    """Query predictions below a threshold, up to the per-batch call cap."""

    allow_under_budget = True

    def __init__(self, expected_batch_size: int | None = None, *, threshold: float = 0.95):
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be a finite probability")
        self.expected_batch_size = expected_batch_size
        self.threshold = float(threshold)

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        _validate_audit_count(audit_count, query_budget, allowed=False)
        items = _validated(predictions, query_budget, self.expected_batch_size)
        eligible = (item for item in items if item.confidence < self.threshold)
        chosen = sorted(eligible, key=lambda item: (item.confidence, item.id))[:query_budget]
        return [Selection(item.id, "fallback") for item in chosen]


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


class AdaptiveAuditPolicy:
    """Exploratory audit allocation using only earlier queried audit answers.

    The latest five audit batches estimate student/teacher disagreement with a
    Beta(1, 3) prior. The next batch receives round(budget * posterior_mean)
    audit slots, bounded between 2 and ``max_audits``. The total query budget
    never changes; all remaining slots query low-confidence predictions.
    """

    def __init__(self, expected_batch_size: int | None = None, *,
                 initial_audits: int = 4, max_audits: int = 10, window: int = 5):
        if (type(initial_audits) is not int or type(max_audits) is not int or
                not 2 <= initial_audits <= max_audits or
                type(window) is not int or window < 1):
            raise ValueError("invalid adaptive audit settings")
        self.expected_batch_size = expected_batch_size
        self.next_audits = initial_audits
        self.max_audits = max_audits
        self.recent: deque[tuple[int, int]] = deque(maxlen=window)
        self._last_budget: int | None = None

    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> list[Selection]:
        if audit_count != self.max_audits:
            raise ValueError("adaptive audit_count must equal the configured maximum")
        self._last_budget = query_budget
        slots = min(self.next_audits, audit_count, query_budget)
        return MixedAuditPolicy(self.expected_batch_size).select(
            predictions, query_budget, slots, seed)

    def observe(self, predictions, selections, teacher_results) -> None:
        """Update future allocation from released teacher labels; no scorer input."""
        by_id = {prediction.id: prediction for prediction in predictions}
        audited = [choice for choice in selections if choice.reason == "audit"]
        if not audited or any(choice.id not in by_id or choice.id not in teacher_results
                              for choice in audited):
            raise ValueError("adaptive policy requires its queried audit results")
        disagreements = sum(by_id[choice.id].label != teacher_results[choice.id].teacher_label
                            for choice in audited)
        self.recent.append((disagreements, len(audited)))
        numerator = 1 + sum(mismatches for mismatches, _ in self.recent)
        denominator = 4 + sum(count for _, count in self.recent)
        if self._last_budget is None:
            raise ValueError("select must precede observe")
        self.next_audits = min(self.max_audits,
                               max(2, round(self._last_budget * numerator / denominator)))
