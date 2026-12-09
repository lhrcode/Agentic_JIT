"""Batched, equal-budget JIT replay with teacher labels revealed on selection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable, Hashable, Mapping, Protocol, Sequence

from src.policies import Selection


class ExampleLike(Protocol):
    id: Hashable
    text: str


class PredictionLike(Protocol):
    id: Hashable
    label: str
    confidence: float
    probabilities: Mapping[str, float]
    model_version: str


class TeacherResultLike(Protocol):
    id: Hashable
    teacher_label: str
    input_tokens: int
    output_tokens: int
    cost: float
    latency_ms: float
    status: str


class TeacherLike(Protocol):
    def query(self, examples: Sequence[ExampleLike]) -> Sequence[TeacherResultLike]: ...


class StudentLike(Protocol):
    def fit(self, labeled_examples: Sequence[tuple[ExampleLike, str]]) -> str: ...
    def predict(self, examples: Sequence[ExampleLike]) -> Sequence[PredictionLike]: ...


class PolicyLike(Protocol):
    def select(self, predictions: Sequence[PredictionLike], query_budget: int,
               audit_count: int, seed: int) -> Sequence[Selection]: ...


@dataclass(frozen=True)
class BatchConfig:
    run_id: str
    seed: int
    warmup_size: int
    batch_size: int
    query_budget: int
    audit_count: int = 0


@dataclass(frozen=True)
class Event:
    run_id: str
    example_id: Hashable
    batch: int
    seed: int
    model_version: str | None
    prediction: str | None
    probabilities: Mapping[str, float] | None
    confidence: float | None
    query_reason: str | None
    teacher_label: str | None
    returned_answer: str
    label_available_at: int | None
    teacher_input_tokens: int
    teacher_output_tokens: int
    teacher_cost: float
    teacher_latency_ms: float


@dataclass(frozen=True)
class TrainingEvent:
    run_id: str
    after_batch: int
    model_version: str
    available_label_ids: tuple[Hashable, ...]


@dataclass(frozen=True)
class BatchTiming:
    batch: int
    predict_ms: float
    select_ms: float
    replay_teacher_ms: float
    fit_ms: float
    total_replay_wall_ms: float


@dataclass(frozen=True)
class ExperimentResult:
    config: BatchConfig
    events: tuple[Event, ...]
    training_events: tuple[TrainingEvent, ...]
    batch_timings: tuple[BatchTiming, ...] = ()

    def to_dict(self) -> dict:
        return {"config": asdict(self.config),
                "events": [asdict(event) for event in self.events],
                "training_events": [asdict(event) for event in self.training_events],
                "batch_timings": [asdict(timing) for timing in self.batch_timings]}


def _index_by_id(items: Sequence, expected_ids: set[Hashable], kind: str) -> dict:
    indexed = {item.id: item for item in items}
    if len(indexed) != len(items) or set(indexed) != expected_ids:
        raise ValueError(f"{kind} must contain exactly one result for every requested ID")
    return indexed


def _query(teacher: TeacherLike, requested: Sequence[ExampleLike]) -> dict:
    results = list(teacher.query(requested))
    indexed = _index_by_id(results, {item.id for item in requested}, "teacher")
    for result in results:
        if result.status != "ok" or not result.teacher_label:
            raise ValueError(f"teacher did not return a valid label for {result.id!r}")
        if (type(result.input_tokens) is not int or result.input_tokens < 0 or
                type(result.output_tokens) is not int or result.output_tokens < 0 or
                any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    for value in (result.cost, result.latency_ms))):
            raise ValueError("teacher usage must have nonnegative integer tokens and finite costs/latency")
    return indexed


def _validate_prediction(prediction: PredictionLike, version: str) -> None:
    """Reject malformed predictions before policy selection or teacher queries."""
    probabilities = prediction.probabilities
    if (prediction.model_version != version or not isinstance(prediction.label, str) or
            not isinstance(probabilities, Mapping) or not probabilities or
            prediction.label not in probabilities or
            any(not isinstance(label, str) or
                type(value) not in (int, float) or not math.isfinite(value) or
                not 0 <= value <= 1 for label, value in probabilities.items()) or
            not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5) or
            not math.isclose(probabilities[prediction.label], max(probabilities.values()), abs_tol=1e-5) or
            type(prediction.confidence) not in (int, float) or
            not math.isfinite(prediction.confidence) or
            not math.isclose(prediction.confidence, max(probabilities.values()), abs_tol=1e-5)):
        raise ValueError("invalid student prediction or model version")


def run_experiment(examples: Sequence[ExampleLike], *, config: BatchConfig,
                   student_factory: Callable[[], StudentLike],
                   teacher_factory: Callable[[], TeacherLike], policy: PolicyLike,
                   retrain_decider: Callable[[int, tuple[Event, ...], int, int], bool] | None = None
                   ) -> ExperimentResult:
    """Run one fresh replay; never accept or expose ground truth to components."""
    items = list(examples)
    if not config.run_id or type(config.seed) is not int:
        raise ValueError("run_id and integer seed are required")
    if not 0 < config.warmup_size < len(items) or config.batch_size <= 0:
        raise ValueError("invalid warmup or batch size")
    if (len(items) - config.warmup_size) % config.batch_size:
        raise ValueError("stream must contain only complete batches")
    if not 0 < config.query_budget <= config.batch_size:
        raise ValueError("invalid query budget")
    if len({item.id for item in items}) != len(items):
        raise ValueError("example IDs must be unique across the run")
    student, teacher = student_factory(), teacher_factory()
    warmup = items[:config.warmup_size]
    warmup_start = perf_counter()
    warmup_results = _query(teacher, warmup)
    warmup_teacher_ms = (perf_counter() - warmup_start) * 1000
    labels: list[tuple[ExampleLike, str]] = []
    events: list[Event] = []
    training: list[TrainingEvent] = []
    for item in warmup:
        result = warmup_results[item.id]
        labels.append((item, result.teacher_label))
        events.append(Event(config.run_id, item.id, 0, config.seed, None, None, None, None,
                            "warmup", result.teacher_label, result.teacher_label, 0,
                            result.input_tokens, result.output_tokens, result.cost, result.latency_ms))
    fit_start = perf_counter()
    version = student.fit(tuple(labels))
    warmup_fit_ms = (perf_counter() - fit_start) * 1000
    training.append(TrainingEvent(config.run_id, 0, version, tuple(item.id for item, _ in labels)))
    timings = [BatchTiming(0, 0.0, 0.0, warmup_teacher_ms, warmup_fit_ms,
                           (perf_counter() - warmup_start) * 1000)]

    total_batches = (len(items) - config.warmup_size) // config.batch_size
    pending_labels = 0
    for batch_index, offset in enumerate(range(config.warmup_size, len(items), config.batch_size), start=1):
        batch_start = perf_counter()
        batch = items[offset:offset + config.batch_size]
        by_id = {item.id: item for item in batch}
        predictions = _index_by_id(list(student.predict(tuple(batch))), set(by_id), "prediction")
        for prediction in predictions.values():
            _validate_prediction(prediction, version)
        predict_ms = (perf_counter() - batch_start) * 1000
        # The selector receives only saved predictions, never teacher or evaluation labels.
        select_start = perf_counter()
        ordered_predictions = tuple(predictions[item.id] for item in batch)
        saved_predictions = {
            item.id: (prediction.label, dict(prediction.probabilities),
                      prediction.confidence, prediction.model_version)
            for item, prediction in ((item, predictions[item.id]) for item in batch)
        }
        selections = list(policy.select(ordered_predictions, config.query_budget,
                                        config.audit_count, config.seed + batch_index))
        selected = {choice.id: choice for choice in selections}
        allowed_count = (0 <= len(selections) <= config.query_budget
                         if getattr(policy, "allow_under_budget", False)
                         else len(selections) == config.query_budget)
        if not allowed_count or len(selected) != len(selections) or not set(selected) <= set(by_id):
            raise ValueError("policy violated the unique, in-batch query budget")
        if any(choice.reason not in ("fallback", "audit", "random") for choice in selections):
            raise ValueError("invalid query reason")
        select_ms = (perf_counter() - select_start) * 1000
        teacher_start = perf_counter()
        teacher_results = (_query(teacher, [by_id[choice.id] for choice in selections])
                           if selections else {})
        replay_teacher_ms = (perf_counter() - teacher_start) * 1000
        observer = getattr(policy, "observe", None)
        if callable(observer):
            observer(ordered_predictions, selections, teacher_results)
        new_labels = []
        for item in batch:
            predicted_label, probabilities, confidence, predicted_version = saved_predictions[item.id]
            chosen = selected.get(item.id)
            result = teacher_results.get(item.id)
            if chosen:
                new_labels.append((item, result.teacher_label))
            events.append(Event(
                config.run_id, item.id, batch_index, config.seed, version,
                predicted_label, probabilities, confidence,
                chosen.reason if chosen else None, result.teacher_label if result else None,
                result.teacher_label if result else predicted_label,
                batch_index if result else None,
                result.input_tokens if result else 0, result.output_tokens if result else 0,
                result.cost if result else 0.0, result.latency_ms if result else 0.0))
        labels.extend(new_labels)
        pending_labels += len(new_labels)
        fit_start = perf_counter()
        batch_events = tuple(events[-len(batch):])
        do_fit = (True if retrain_decider is None else
                  retrain_decider(batch_index, batch_events, pending_labels,
                                  total_batches - batch_index))
        if type(do_fit) is not bool:
            raise ValueError("retrain decider must return a boolean")
        if do_fit:
            version = student.fit(tuple(labels))
            pending_labels = 0
            training.append(TrainingEvent(config.run_id, batch_index, version,
                                          tuple(item.id for item, _ in labels)))
        fit_ms = (perf_counter() - fit_start) * 1000 if do_fit else 0.0
        timings.append(BatchTiming(batch_index, predict_ms, select_ms, replay_teacher_ms,
                                   fit_ms, (perf_counter() - batch_start) * 1000))
    return ExperimentResult(config, tuple(events), tuple(training), tuple(timings))
