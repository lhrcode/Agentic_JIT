"""Score a completed run only after its predictions and selections are fixed."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median
from typing import Hashable, Mapping, Sequence

from src.runner.batch import Event, ExperimentResult


def _rate(values: Sequence[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _ece(scored: Sequence[tuple[float, bool]], bins: int = 10) -> float | None:
    if not scored:
        return None
    if bins < 1:
        raise ValueError("bins must be positive")
    grouped: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    for confidence, correct in scored:
        grouped[min(int(confidence * bins), bins - 1)].append((confidence, correct))
    return sum(len(rows) / len(scored) *
               abs(sum(conf for conf, _ in rows) / len(rows) -
                   sum(correct for _, correct in rows) / len(rows))
               for rows in grouped.values())


def risk_coverage(events: Sequence[Event], ground_truth: Mapping[Hashable, str]) -> list[dict]:
    """Student error among top-confidence prefixes of the scored stream."""
    stream = [event for event in events if event.batch > 0]
    ranked = sorted(stream, key=lambda event: (-event.confidence, event.example_id))
    errors = 0
    points = []
    for count, event in enumerate(ranked, start=1):
        errors += event.prediction != ground_truth[event.example_id]
        points.append({"coverage": count / len(stream), "risk": errors / count,
                       "accepted": count, "errors": errors})
    return points


def evaluate(result: ExperimentResult, ground_truth: Mapping[Hashable, str]) -> dict:
    """Ground truth enters here, after the runner has returned immutable event logs."""
    events = result.events
    event_ids = {event.example_id for event in events}
    if set(ground_truth) != event_ids or len(event_ids) != len(events):
        raise ValueError("ground truth must match exactly the run's unique IDs")
    stream = [event for event in events if event.batch > 0]
    queried = [event for event in stream if event.query_reason is not None]
    bypass = [event for event in stream if event.query_reason is None]
    audits = [event for event in stream if event.query_reason == "audit"]
    by_batch: dict[int, list[Event]] = defaultdict(list)
    for event in stream:
        by_batch[event.batch].append(event)
    student_pairs = [(event.confidence, event.prediction == ground_truth[event.example_id])
                     for event in stream]
    per_class = defaultdict(list)
    for event in stream:
        per_class[ground_truth[event.example_id]].append(event.prediction == ground_truth[event.example_id])
    return {
        "run_id": result.config.run_id,
        "warmup_queries": sum(event.query_reason == "warmup" for event in events),
        "stream_queries": len(queried),
        "query_rate": len(queried) / len(stream) if stream else None,
        "student_accuracy_before_feedback": _rate([correct for _, correct in student_pairs]),
        "returned_accuracy": _rate([event.returned_answer == ground_truth[event.example_id]
                                    for event in stream]),
        "bypass_count": len(bypass),
        "bypass_errors": sum(event.prediction != ground_truth[event.example_id] for event in bypass),
        "bypass_error_rate": _rate([event.prediction != ground_truth[event.example_id] for event in bypass]),
        "audit_count": len(audits),
        "audit_student_errors": sum(event.prediction != ground_truth[event.example_id] for event in audits),
        "audit_teacher_disagreements": sum(event.prediction != event.teacher_label for event in audits),
        "queried_teacher_accuracy": _rate([event.teacher_label == ground_truth[event.example_id]
                                           for event in queried]),
        "queried_teacher_agreement": _rate([event.prediction == event.teacher_label for event in queried]),
        "teacher_input_tokens": sum(event.teacher_input_tokens for event in events),
        "teacher_output_tokens": sum(event.teacher_output_tokens for event in events),
        "teacher_cost_including_warmup": sum(event.teacher_cost for event in events),
        "teacher_latency_median_ms": median(event.teacher_latency_ms for event in events
                                             if event.query_reason is not None),
        "student_ece": _ece(student_pairs),
        "student_accuracy_by_batch": {
            batch: _rate([event.prediction == ground_truth[event.example_id] for event in rows])
            for batch, rows in sorted(by_batch.items())},
        "returned_accuracy_by_batch": {
            batch: _rate([event.returned_answer == ground_truth[event.example_id] for event in rows])
            for batch, rows in sorted(by_batch.items())},
        "student_accuracy_by_class": {label: _rate(values) for label, values in sorted(per_class.items())},
        "query_reasons": dict(Counter(event.query_reason for event in events)),
        "risk_coverage": risk_coverage(stream, ground_truth),
        "cost_scope": "teacher calls only; A's embedding, training and student usage pending integration",
    }
