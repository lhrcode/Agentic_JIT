"""Select a student head at each retrain using independent teacher validation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from src.contracts import Example, Prediction
from .classifier import FrozenLogisticStudent
from .embeddings import Encoder
from .usage import UsageRecord


def _macro_f1(expected: Sequence[str], predicted: Sequence[str]) -> float:
    labels = sorted(set(expected) | set(predicted))
    scores = []
    for label in labels:
        tp = sum(y == label and p == label for y, p in zip(expected, predicted))
        fp = sum(y != label and p == label for y, p in zip(expected, predicted))
        fn = sum(y == label and p != label for y, p in zip(expected, predicted))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


class ValidationSelectedStudent:
    """Fit plain and balanced LR, choosing only from held-out teacher labels.

    The validation set is fixed before the stream starts. It never contains
    scorer truth, and must be disjoint from every cumulative training set.
    All candidate training and validation inference are charged to usage_records.
    """

    def __init__(self, encoder: Encoder, validation: Sequence[tuple[Example, str]], *,
                 labels: Sequence[str], seed: int = 0, compute_cost_per_hour: float = 0.0,
                 bge_encoder: Encoder | None = None,
                 bge_balanced: bool = False):
        pairs = tuple(validation)
        if not pairs or len({item.id for item, _ in pairs}) != len(pairs):
            raise ValueError("validation requires unique, nonempty examples")
        allowed = set(labels)
        if any(not item.id or not item.text or label not in allowed for item, label in pairs):
            raise ValueError("invalid validation example or teacher label")
        self.validation = pairs
        self.encoder = encoder
        self.candidates = {
            "plain": FrozenLogisticStudent(encoder, labels=labels, seed=seed,
                                            compute_cost_per_hour=compute_cost_per_hour),
            "balanced": FrozenLogisticStudent(encoder, labels=labels, seed=seed,
                                               class_weight="balanced",
                                               compute_cost_per_hour=compute_cost_per_hour),
        }
        if bge_encoder is not None:
            self.candidates["bge"] = FrozenLogisticStudent(
                bge_encoder, labels=labels, seed=seed,
                compute_cost_per_hour=compute_cost_per_hour)
            if bge_balanced:
                self.candidates["bge_balanced"] = FrozenLogisticStudent(
                    bge_encoder, labels=labels, seed=seed,
                    class_weight="balanced", compute_cost_per_hour=compute_cost_per_hour)
        elif bge_balanced:
            raise ValueError("bge_balanced requires bge_encoder")
        self.encoder_fingerprints = {name: model.encoder.fingerprint
                                     for name, model in self.candidates.items()}
        self.usage_records: list[UsageRecord] = []
        self.selection_trace: list[dict] = []
        self.selected_name: str | None = None
        self.model_version: str | None = None

    def _record(self, model: FrozenLogisticStudent, operation, *args):
        before = len(model.usage_records)
        result = operation(*args)
        self.usage_records.extend(model.usage_records[before:])
        return result

    def fit(self, labeled_examples: Sequence[tuple[Example, str]]) -> str:
        pairs = tuple(labeled_examples)
        if set(item.id for item, _ in pairs) & {item.id for item, _ in self.validation}:
            raise ValueError("validation examples must be disjoint from released training labels")
        expected = [label for _, label in self.validation]
        examples = [item for item, _ in self.validation]
        candidates = []
        for name, model in self.candidates.items():
            version = self._record(model, model.fit, pairs)
            predictions = self._record(model, model.predict, examples)
            predicted = [row.label for row in predictions]
            agreement = sum(y == p for y, p in zip(expected, predicted)) / len(expected)
            candidates.append({"name": name, "version": version,
                               "teacher_agreement": agreement,
                               "teacher_macro_f1": _macro_f1(expected, predicted)})
        # In an exact tie, prefer the simpler MiniLM heads.
        selected = max(candidates, key=lambda row: (
            row["teacher_agreement"], row["teacher_macro_f1"],
            {"plain": 3, "balanced": 2, "bge": 1, "bge_balanced": 0}[row["name"]]))
        self.selected_name = selected["name"]
        self.model_version = selected["version"]
        self.encoder = self.candidates[self.selected_name].encoder
        self.selection_trace.append({"training_labels": len(pairs),
                                     "selected": self.selected_name,
                                     "candidates": candidates})
        return self.model_version

    def predict(self, examples: Sequence[Example]) -> list[Prediction]:
        if self.selected_name is None:
            raise ValueError("fit must select a model before prediction")
        model = self.candidates[self.selected_name]
        return self._record(model, model.predict, examples)

    def save(self, path: str | Path) -> Path:
        if self.selected_name is None:
            raise ValueError("cannot save an unselected student")
        return self.candidates[self.selected_name].save(path)
