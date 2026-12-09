"""Logistic regression on immutable features, compatible with StudentLike."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Protocol, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import NotFittedError

from src.contracts import Prediction
from .embeddings import Encoder, _atomic_json, _filesystem_path, _vectors
from .usage import UsageRecord, usage_record, validate_rate


class ExampleLike(Protocol):
    id: str
    text: str


def _examples(examples: Sequence[ExampleLike]) -> list[ExampleLike]:
    values = list(examples)
    for item in values:
        if not isinstance(getattr(item, "id", None), str) or not item.id:
            raise ValueError("examples require nonempty string IDs")
        if not isinstance(getattr(item, "text", None), str):
            raise ValueError("examples require text strings")
    if len({item.id for item in values}) != len(values):
        raise ValueError("example IDs must be unique within each call")
    return values


def _label_set(labels: Sequence[str] | None) -> tuple[str, ...] | None:
    if labels is None:
        return None
    if isinstance(labels, (str, bytes)):
        raise ValueError("labels must be a sequence of distinct nonempty strings")
    values = tuple(labels)
    if not values or any(not isinstance(value, str) or not value for value in values) or len(set(values)) != len(values):
        raise ValueError("labels must be a sequence of distinct nonempty strings")
    return tuple(sorted(values))


def _digest(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FrozenLogisticStudent:
    """Fit only cumulative `(example, released_teacher_label)` pairs.

    Tuple pairs intentionally match B's runner. They are not provenance proofs:
    the runner/teacher gate must ensure labels were actually queried. This class
    records exactly what it receives, rejects changed or removed released labels,
    and never reads a label from an example or from student predictions.
    """

    def __init__(self, encoder: Encoder, *, labels: Sequence[str] | None = None,
                 C: float = 1.0, seed: int = 0, max_iter: int = 1000, tol: float = 1e-5,
                 compute_cost_per_hour: float = 0.0,
                 class_weight: str | None = None):
        if isinstance(C, bool) or not isinstance(C, (int, float)) or not math.isfinite(C) or C <= 0:
            raise ValueError("C must be finite and positive")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 2**32 - 1]")
        if type(max_iter) is not int or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive")
        if type(encoder.dimension) is not int or encoder.dimension <= 0 or not encoder.fingerprint:
            raise ValueError("encoder requires a valid dimension and fingerprint")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or balanced")
        self.encoder = encoder
        self.labels = _label_set(labels)
        self.C, self.seed, self.max_iter, self.tol = float(C), seed, max_iter, float(tol)
        self.class_weight = class_weight
        self.compute_cost_per_hour = validate_rate(compute_cost_per_hour)
        self.usage_records: list[UsageRecord] = []
        self.model_version: str | None = None
        self._payload: dict | None = None
        self._provenance: dict[str, dict[str, str]] = {}
        self._classes: tuple[str, ...] = ()
        self._coef = np.empty((0, encoder.dimension), dtype=np.float64)
        self._intercept = np.empty(0, dtype=np.float64)

    @property
    def training_provenance(self) -> tuple[dict[str, str], ...]:
        return tuple(dict(self._provenance[key]) for key in sorted(self._provenance))

    @property
    def training_mode(self) -> str | None:
        return self._payload["mode"] if self._payload is not None else None

    def _encode(self, examples: Sequence[ExampleLike]) -> np.ndarray:
        before = len(self.encoder.usage_records)
        vectors = _vectors(self.encoder.encode([item.text for item in examples]), len(examples), self.encoder.dimension)
        # Append-only event order; copying only this call avoids double charging
        # the encoder's earlier external users or exposing a moving concatenation.
        self.usage_records.extend(self.encoder.usage_records[before:])
        return vectors

    def fit(self, labeled_examples: Sequence[tuple[ExampleLike, str]]) -> str:
        pairs = list(labeled_examples)
        if not pairs:
            raise ValueError("fit requires at least one released teacher label")
        if any(not isinstance(pair, (tuple, list)) or len(pair) != 2 for pair in pairs):
            raise ValueError("fit requires (example, released_teacher_label) pairs")
        examples = _examples([pair[0] for pair in pairs])
        labels = [pair[1] for pair in pairs]
        if any(not isinstance(label, str) or not label for label in labels):
            raise ValueError("teacher labels must be nonempty strings")
        if self.labels is not None and not set(labels) <= set(self.labels):
            raise ValueError("teacher label is outside the configured closed label set")
        provenance = {
            item.id: {"id": item.id, "text_sha256": hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
                      "teacher_label": label}
            for item, label in zip(examples, labels)
        }
        if not set(self._provenance) <= set(provenance):
            raise ValueError("retraining must retain all previously released labels")
        if any(provenance[key] != record for key, record in self._provenance.items()):
            raise ValueError("a previously released label or its input text changed")
        # Input order must not change a matched-seed experiment's fitted state.
        ordered = sorted(zip(examples, labels), key=lambda pair: pair[0].id)
        ordered_examples, ordered_labels = zip(*ordered)
        vectors = self._encode(ordered_examples)
        start = perf_counter()
        classes = tuple(sorted(set(ordered_labels)))
        if len(classes) == 1:
            # sklearn cannot fit one class. A disclosed constant head is the
            # deterministic warm-up fallback until another class is released.
            coef = np.empty((0, self.encoder.dimension), dtype=np.float64)
            intercept = np.empty(0, dtype=np.float64)
            mode, iterations = "constant-one-class", []
        else:
            estimator = LogisticRegression(C=self.C, solver="lbfgs", random_state=self.seed,
                                           class_weight=self.class_weight,
                                           max_iter=self.max_iter, tol=self.tol)
            estimator.fit(vectors, ordered_labels)
            classes = tuple(str(value) for value in estimator.classes_)
            coef, intercept = estimator.coef_.copy(), estimator.intercept_.copy()
            mode, iterations = "logistic-regression", estimator.n_iter_.tolist()
        payload = {
            "schema_version": 1, "encoder_fingerprint": self.encoder.fingerprint,
            "dimension": self.encoder.dimension,
            "config": {"labels": list(self.labels) if self.labels is not None else None,
                       "C": self.C, "seed": self.seed, "max_iter": self.max_iter, "tol": self.tol},
            "mode": mode, "classes": list(classes), "coef": coef.tolist(),
            "intercept": intercept.tolist(), "iterations": iterations,
            "training_provenance": [provenance[key] for key in sorted(provenance)],
        }
        if self.class_weight is not None:
            payload["config"]["class_weight"] = self.class_weight
        version = "lr-" + _digest(payload)[:20]
        self._payload, self._provenance = payload, provenance
        self._classes, self._coef, self._intercept = classes, coef, intercept
        self.model_version = version
        elapsed = (perf_counter() - start) * 1000
        self.usage_records.append(usage_record("student_train", len(examples), elapsed, elapsed, elapsed,
                                              rate=self.compute_cost_per_hour, computed_items=len(examples),
                                              model_version=version))
        return version

    def predict(self, examples: Sequence[ExampleLike]) -> list[Prediction]:
        if self._payload is None:
            raise NotFittedError("student.fit must be called before predict")
        items = _examples(examples)
        if not items:
            return []
        vectors = self._encode(items)
        start = perf_counter()
        if len(self._classes) == 1:
            probabilities = np.ones((len(items), 1), dtype=np.float64)
        elif len(self._classes) == 2:
            logits = vectors @ self._coef[0] + self._intercept[0]
            positive = np.exp(-np.logaddexp(0, -logits))
            probabilities = np.column_stack((1 - positive, positive))
        else:
            logits = vectors @ self._coef.T + self._intercept
            exponentials = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        output_labels = self.labels or self._classes
        records = []
        for item, row in zip(items, probabilities):
            result = dict.fromkeys(output_labels, 0.0)
            result.update({label: float(probability) for label, probability in zip(self._classes, row)})
            label = max(result, key=result.get)
            records.append(Prediction(item.id, label, result[label], result, self.model_version))
        elapsed = (perf_counter() - start) * 1000
        self.usage_records.append(usage_record("student_predict", len(items), elapsed, elapsed, elapsed,
                                              rate=self.compute_cost_per_hour, computed_items=len(items),
                                              model_version=self.model_version))
        return records

    def save(self, path: str | Path) -> Path:
        if self._payload is None:
            raise NotFittedError("cannot checkpoint an unfitted student")
        destination = Path(path)
        _atomic_json(destination, {"model": self._payload, "model_version": self.model_version,
                                   "sha256": _digest(self._payload),
                                   "compute_cost_per_hour": self.compute_cost_per_hour,
                                   "encoder_accounting_state": getattr(self.encoder, "accounting_state", None),
                                   "usage_records": [record.to_dict() for record in self.usage_records]})
        return destination

    @classmethod
    def load(cls, path: str | Path, *, encoder: Encoder,
             compute_cost_per_hour: float | None = None) -> "FrozenLogisticStudent":
        """Load JSON coefficients without pickle or arbitrary code execution."""
        try:
            saved = json.loads(_filesystem_path(path).read_text(encoding="utf-8"))
            payload = saved["model"]
            digest = _digest(payload)
            if payload["schema_version"] != 1 or saved["sha256"] != digest or saved["model_version"] != "lr-" + digest[:20]:
                raise ValueError("checkpoint integrity or version mismatch")
            if payload["encoder_fingerprint"] != encoder.fingerprint or payload["dimension"] != encoder.dimension:
                raise ValueError("checkpoint encoder identity differs from the supplied encoder")
            rate = saved["compute_cost_per_hour"] if compute_cost_per_hour is None else compute_cost_per_hour
            student = cls(encoder, **payload["config"], compute_cost_per_hour=rate)
            classes = _label_set(payload["classes"])
            if list(classes) != payload["classes"] or (student.labels is not None and not set(classes) <= set(student.labels)):
                raise ValueError("invalid checkpoint class order")
            coef = np.asarray(payload["coef"], dtype=np.float64)
            intercept = np.asarray(payload["intercept"], dtype=np.float64)
            n_rows = 0 if len(classes) == 1 else 1 if len(classes) == 2 else len(classes)
            if n_rows == 0:
                if coef.size != 0:
                    raise ValueError("constant head has unexpected coefficients")
                coef = np.empty((0, encoder.dimension), dtype=np.float64)
            if coef.shape != (n_rows, encoder.dimension) or intercept.shape != (n_rows,):
                raise ValueError("invalid checkpoint coefficient shape")
            if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
                raise ValueError("invalid checkpoint coefficient values")
            expected_mode = "constant-one-class" if len(classes) == 1 else "logistic-regression"
            if payload["mode"] != expected_mode:
                raise ValueError("invalid checkpoint mode")
            provenance = {record["id"]: record for record in payload["training_provenance"]}
            if not provenance or len(provenance) != len(payload["training_provenance"]):
                raise ValueError("invalid checkpoint training provenance")
            for key, record in provenance.items():
                if not isinstance(key, str) or not key or record["teacher_label"] not in classes or not isinstance(record["text_sha256"], str) or len(record["text_sha256"]) != 64:
                    raise ValueError("invalid checkpoint training record")
            student._payload, student._provenance = payload, provenance
            student._classes, student._coef, student._intercept = classes, coef, intercept
            student.model_version = saved["model_version"]
            student.usage_records = [UsageRecord(**record) for record in saved["usage_records"]]
            state = saved.get("encoder_accounting_state")
            if state is not None and hasattr(encoder, "restore_accounting_state"):
                encoder.restore_accounting_state(state)
            return student
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid student checkpoint: {exc}") from exc


def student_factory(encoder_factory, *, labels: Sequence[str] | None = None, **kwargs):
    """Return B runner's zero-argument factory; each call gets fresh model/ledger state."""
    return lambda: FrozenLogisticStudent(encoder_factory(), labels=labels, **kwargs)
