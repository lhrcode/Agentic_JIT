"""System baselines with sequential label release and auditable cost records.

This module does not import ground-truth data. Scoring happens after a run, in
``score_run``. Every call to ``run_baseline`` owns fresh cache/training state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


METHODS = ("always_teacher", "exact_cache", "semantic_cache", "fixed_student", "threshold_cascade", "decider")


@dataclass
class BaselineRun:
    method: str
    events: list[dict[str, Any]]
    usage: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mapping(record: Any) -> dict[str, Any]:
    if hasattr(record, "to_dict"):
        return record.to_dict()
    if is_dataclass(record):
        return asdict(record)
    return dict(record)


class _Meter:
    def __init__(self, hourly_compute_cost: float):
        self.hourly_compute_cost = hourly_compute_cost
        self.usage: list[dict[str, Any]] = []
        self.teacher_cost = 0.0
        self.teacher_calls = 0
        self.compute_cost = 0.0

    @property
    def total_cost(self) -> float:
        return self.teacher_cost + self.compute_cost

    def call(self, fn: Callable, *, phase: str, operation: str, after_request: int,
             provider: Any = None, items: int = 1) -> tuple[Any, float]:
        before = len(getattr(provider, "usage_records", ()))
        start = time.perf_counter()
        value = fn()
        wall_ms = (time.perf_counter() - start) * 1000
        records = getattr(provider, "usage_records", ())[before:]
        if records:
            # Student usage already contains exclusive classifier work plus the
            # encoder children. Charge that list once, never the inclusive timer.
            for record in records:
                record = _mapping(record)
                cost = float(record.get("deployment_cost", record.get("cost", 0.0)))
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("component deployment cost must be finite and nonnegative")
                self.compute_cost += cost
                self.usage.append({**record, "phase": phase, "after_request": after_request,
                                   "deployment_cost": cost, "chargeable": True})
            self.usage.append({"operation": operation + "_inclusive_wall", "phase": phase,
                               "after_request": after_request, "items": items, "wall_ms": wall_ms,
                               "deployment_cost": 0.0, "chargeable": False})
        else:
            cost = wall_ms / 3_600_000 * self.hourly_compute_cost
            self.compute_cost += cost
            self.usage.append({"operation": operation, "phase": phase,
                               "after_request": after_request, "items": items,
                               "wall_ms": wall_ms, "compute_ms": wall_ms,
                               "deployment_compute_ms": wall_ms, "cost": cost,
                               "deployment_cost": cost, "chargeable": True})
        return value, wall_ms

    def query(self, teacher: Any, example: Any, *, phase: str, after_request: int,
              labels: set[str]) -> tuple[Any, float]:
        start = time.perf_counter()
        results = list(teacher.query([example]))
        wall_ms = (time.perf_counter() - start) * 1000
        if len(results) != 1 or results[0].id != example.id:
            raise ValueError("teacher must return exactly the selected example ID")
        result = results[0]
        if result.status != "ok" or result.teacher_label not in labels:
            raise ValueError(f"teacher returned an invalid label/status for {example.id}")
        if not math.isfinite(result.cost) or result.cost < 0:
            raise ValueError("teacher cost must be finite and nonnegative")
        self.teacher_cost += result.cost
        self.teacher_calls += 1
        self.usage.append({"operation": "teacher", "phase": phase,
                           "after_request": after_request, "id": example.id,
                           "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                           "deployment_cost": result.cost, "recorded_teacher_latency_ms": result.latency_ms,
                           "wall_ms": wall_ms, "chargeable": True})
        return result, wall_ms


def run_baseline(
    method: str, *, warmup: Sequence[Any], stream: Sequence[Any], labels: Sequence[str],
    teacher: Any = None, student: Any = None, encoder: Any = None, decider: Any = None,
    threshold: float = 0.8, semantic_threshold: float = 0.9,
    retrain_every: int = 200, hourly_compute_cost: float = 0.0,
) -> BaselineRun:
    """Run one system; callers supply fresh teacher/model/encoder instances.

    ``warmup`` and ``stream`` contain only id/text records. Classifiers query all
    warm-up labels and train once before scoring. Caches process warm-up in order
    and populate only on misses. Decider needs neither teacher nor training.
    Costs cover the whole horizon; accuracy is measured on stream IDs only.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    if len(set(labels)) != len(labels) or len(labels) < 2:
        raise ValueError("labels must contain at least two distinct values")
    if not 0 <= threshold <= 1 or not -1 <= semantic_threshold <= 1:
        raise ValueError("invalid threshold")
    if retrain_every < 1 or not math.isfinite(hourly_compute_cost) or hourly_compute_cost < 0:
        raise ValueError("invalid retraining interval or compute price")
    examples = list(warmup) + list(stream)
    ids = [example.id for example in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("warm-up and stream IDs must be unique and disjoint")
    if method != "decider" and teacher is None:
        raise ValueError("this method requires a teacher")
    classifier = method in {"fixed_student", "threshold_cascade"}
    if classifier and (student is None or not warmup):
        raise ValueError("classifier baselines require a student and nonempty warm-up")
    if method == "semantic_cache" and encoder is None:
        raise ValueError("semantic cache requires an encoder")
    if method == "decider" and decider is None:
        raise ValueError("decider baseline requires a real decider adapter")

    meter = _Meter(hourly_compute_cost)
    events: list[dict[str, Any]] = []
    exact: dict[str, str] = {}
    semantic_vectors = None
    semantic_labels: list[str] = []
    training: list[tuple[Any, str]] = []
    trained_count = 0
    model_version: str | None = None
    allowed = set(labels)
    run_start = time.perf_counter()

    def fit(phase: str, after_request: int) -> None:
        nonlocal trained_count, model_version
        model_version, _ = meter.call(lambda: student.fit(list(training)), phase=phase,
                                     operation="student_fit", after_request=after_request,
                                     provider=student, items=len(training))
        trained_count = len(training)

    for index, example in enumerate(examples):
        phase = "warmup" if index < len(warmup) else "stream"
        request_number = index + 1
        request_start = time.perf_counter()
        prediction = None
        teacher_result = None
        similarity = None
        reason = "teacher"

        if classifier and phase == "warmup":
            reason = "warmup"
        elif method in {"fixed_student", "threshold_cascade", "decider"}:
            model = decider if method == "decider" else student
            predictions, _ = meter.call(lambda: model.predict([example]), phase=phase,
                                        operation="decider_predict" if method == "decider" else "student_predict",
                                        after_request=request_number, provider=model)
            if len(predictions) != 1 or predictions[0].id != example.id:
                raise ValueError("prediction must match the requested example")
            prediction = predictions[0]
            if prediction.label not in allowed or not math.isfinite(prediction.confidence) or not 0 <= prediction.confidence <= 1:
                raise ValueError("invalid prediction label or confidence")
            reason = "fallback" if method == "threshold_cascade" and prediction.confidence < threshold else "student"
        elif method == "exact_cache":
            cached_label, _ = meter.call(lambda: exact.get(example.text), phase=phase,
                                         operation="exact_cache_lookup", after_request=request_number)
            reason = "cache_hit" if cached_label is not None else "cache_miss"
        elif method == "semantic_cache":
            vector, _ = meter.call(lambda: np.asarray(encoder.encode([example.text]), dtype=float)[0],
                                  phase=phase, operation="embedding", after_request=request_number,
                                  provider=encoder)
            if vector.ndim != 1 or not np.isfinite(vector).all():
                raise ValueError("encoder must produce a finite vector")
            norm = np.linalg.norm(vector)
            vector = vector / norm if norm else np.zeros_like(vector)
            if semantic_labels:
                similarities, _ = meter.call(lambda: np.einsum("ij,j->i", semantic_vectors[:len(semantic_labels)], vector),
                                             phase=phase, operation="semantic_cache_lookup",
                                             after_request=request_number)
                nearest = int(np.argmax(similarities))
                similarity = float(similarities[nearest])
                # A zero vector has no semantic information and must not hit.
                reason = "cache_hit" if norm > 0 and similarity >= semantic_threshold else "cache_miss"
            else:
                reason = "cache_miss"

        query = reason in {"teacher", "warmup", "fallback", "cache_miss"}
        if query:
            teacher_result, _ = meter.query(teacher, example, phase=phase,
                                            after_request=request_number, labels=allowed)
            returned = teacher_result.teacher_label
            if classifier:
                training.append((example, returned))
            if method == "exact_cache":
                meter.call(lambda: exact.__setitem__(example.text, returned), phase=phase,
                           operation="exact_cache_insert", after_request=request_number)
            if method == "semantic_cache" and norm > 0:
                def insert_semantic():
                    nonlocal semantic_vectors
                    if semantic_vectors is None:
                        semantic_vectors = np.empty((len(examples), len(vector)), dtype=vector.dtype)
                    semantic_vectors[len(semantic_labels)] = vector
                    semantic_labels.append(returned)
                meter.call(insert_semantic, phase=phase, operation="semantic_cache_insert",
                           after_request=request_number)
        elif reason == "cache_hit":
            returned = exact[example.text] if method == "exact_cache" else semantic_labels[nearest]
        else:
            returned = prediction.label

        event = {
            "id": example.id, "phase": phase, "request_number": request_number,
            "stream_index": None if phase == "warmup" else index - len(warmup),
            "returned_label": returned, "reason": reason, "teacher_queried": query,
            "student_label_before_query": None if prediction is None else prediction.label,
            "confidence_before_query": None if prediction is None else prediction.confidence,
            "probabilities_before_query": None if prediction is None else dict(prediction.probabilities),
            "model_version_before_query": None if prediction is None else prediction.model_version,
            "teacher_label": None if teacher_result is None else teacher_result.teacher_label,
            "teacher_cost": 0.0 if teacher_result is None else teacher_result.cost,
            "semantic_similarity": similarity,
            "response_wall_ms": (time.perf_counter() - request_start) * 1000,
        }
        events.append(event)  # Record prediction before any new fit.
        if classifier and request_number == len(warmup):
            fit("warmup", request_number)
        elif method == "threshold_cascade" and phase == "stream":
            completed = index - len(warmup) + 1
            # A trailing fit that cannot affect a later request is unnecessary.
            if completed % retrain_every == 0 and completed < len(stream) and len(training) > trained_count:
                fit("stream", request_number)
        event["cumulative_teacher_calls"] = meter.teacher_calls
        event["cumulative_deployment_cost"] = meter.total_cost

    metadata = {
        "warmup_count": len(warmup), "stream_count": len(stream), "labels": list(labels),
        "threshold": threshold if method == "threshold_cascade" else None,
        "semantic_threshold": semantic_threshold if method == "semantic_cache" else None,
        "retrain_every": retrain_every if method == "threshold_cascade" else None,
        "compute_cost_per_hour": hourly_compute_cost,
        "run_wall_ms": (time.perf_counter() - run_start) * 1000,
        "scored_ids": [example.id for example in stream],
        "cost_scope": "all warm-up and stream requests; accuracy uses stream only",
        "cache_population": "sequential teacher-queried misses only; zero semantic vectors are not indexed" if "cache" in method else None,
        "teacher_latency_mode": "recorded annotation latency; replay wall time is separate",
        "final_fit_policy": "skip retraining after the final scored request; finite observed horizon",
    }
    used_encoder = encoder if encoder is not None else getattr(student, "encoder", None)
    if used_encoder is not None:
        base_encoder = getattr(used_encoder, "encoder", used_encoder)
        metadata["encoder_device"] = getattr(base_encoder, "device", "cpu")
    if method == "decider":
        metadata["decider"] = getattr(decider, "metadata", {})
    elif getattr(teacher, "campaign_manifest", None) is not None:
        metadata["teacher_campaign"] = teacher.campaign_manifest
    return BaselineRun(method, events, meter.usage, metadata)


def score_run(run: BaselineRun, truth: Mapping[str, str]) -> dict[str, Any]:
    """Post-run scorer. Truth is deliberately absent from run_baseline's API."""
    scored = [event for event in run.events if event["phase"] == "stream"]
    missing = {event["id"] for event in scored} - set(truth)
    if missing:
        raise ValueError(f"ground truth missing for {len(missing)} scored IDs")
    bypassed = [event for event in scored if not event["teacher_queried"]]
    student = [event for event in scored if event["student_label_before_query"] is not None]

    def accuracy(events: list[dict], key: str) -> float | None:
        return sum(event[key] == truth[event["id"]] for event in events) / len(events) if events else None

    phase_costs = {phase: sum(row.get("deployment_cost", 0.0) for row in run.usage if row["phase"] == phase)
                   for phase in ("warmup", "stream")}
    return {
        "method": run.method, "scored_count": len(scored),
        "returned_accuracy": accuracy(scored, "returned_label"),
        "student_accuracy_before_query": accuracy(student, "student_label_before_query"),
        "bypass_count": len(bypassed),
        "bypass_error_rate": None if not bypassed else 1 - accuracy(bypassed, "returned_label"),
        "stream_teacher_calls": sum(event["teacher_queried"] for event in scored),
        "total_teacher_calls": sum(event["teacher_queried"] for event in run.events),
        "teacher_query_fraction": sum(event["teacher_queried"] for event in scored) / len(scored) if scored else None,
        "deployment_cost": sum(phase_costs.values()), "cost_by_phase": phase_costs,
        "physical_local_compute_cost": sum(row.get("cost", 0.0) for row in run.usage if row["operation"] != "teacher"),
        "input_tokens": sum(row.get("input_tokens", 0) for row in run.usage),
        "output_tokens": sum(row.get("output_tokens", 0) for row in run.usage),
        "teacher_input_tokens": sum(row.get("input_tokens", 0) for row in run.usage if row["operation"] == "teacher"),
        "teacher_output_tokens": sum(row.get("output_tokens", 0) for row in run.usage if row["operation"] == "teacher"),
        "mean_response_wall_ms": sum(event["response_wall_ms"] for event in scored) / len(scored) if scored else None,
    }


def break_even(run: BaselineRun, reference: BaselineRun) -> dict[str, Any]:
    """First strict cost crossover and first crossover sustained to this horizon.

    There is no extrapolation. Costs include setup/warm-up and checkpoint fitting.
    Both runs must contain exactly the same ordered requests and scored phase.
    """
    if reference.method != "always_teacher":
        raise ValueError("reference must be always_teacher")
    left = [(row["id"], row["phase"]) for row in run.events]
    right = [(row["id"], row["phase"]) for row in reference.events]
    if left != right:
        raise ValueError("break-even needs identical ordered request horizons")
    cheaper = [a["cumulative_deployment_cost"] < b["cumulative_deployment_cost"]
               for a, b in zip(run.events, reference.events)]
    eligible = [i for i, event in enumerate(run.events) if event["phase"] == "stream"]
    first = next((i + 1 for i in eligible if cheaper[i]), None)
    suffix_cheaper = True
    sustained = None
    for i in reversed(range(len(cheaper))):
        suffix_cheaper = suffix_cheaper and cheaper[i]
        if suffix_cheaper and run.events[i]["phase"] == "stream":
            sustained = i + 1
    return {"first_cheaper_request": first, "sustained_cheaper_request_in_observed_horizon": sustained,
            "observed_request_count": len(run.events), "includes_warmup": True,
            "definition": "strictly lower cumulative deployment cost than always_teacher; observed horizon only"}
