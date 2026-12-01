"""Native zero-shot Strands Decider adapter, not an AutoModel classifier.

Official v2 API verified against the model card and strands-decider 0.4.0 on
2026-11-30. Choice descriptions convey label semantics without demonstrations.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

from src.contracts import Prediction

DECIDER_MODEL_ID = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
DECIDER_REVISION = "eca68159a790d1e7ff93559d166dc3fbe24d5975"
TREC_CRITERIA = {
    "ABBR": "An abbreviation or acronym, or the expanded meaning of one.",
    "DESC": "A description, definition, explanation, reason, or manner of doing something.",
    "ENTY": "An entity such as an animal, substance, object, product, event, language, or other thing.",
    "HUM": "A person, group of people, organization, or occupation.",
    "LOC": "A location such as a country, city, place, mountain, or body of water.",
    "NUM": "A number, count, date, duration, age, amount, distance, or other numerical value.",
}
TREC_INSTRUCTIONS = "Classify the question by the type of answer it asks for. Choose its TREC coarse question category."


class StrandsDecider:
    """Lazy, pinned native decision engine returning shared Prediction records.

    ``engine`` and ``request_factory`` are dependency-injection seams for tests;
    normal usage loads the official model and its typed request implementation.
    For shared confidence semantics we use maximum option probability; the SDK's
    chance-adjusted confidence is retained separately in usage records.
    """

    def __init__(self, model_id: str = DECIDER_MODEL_ID, *, revision: str | None = DECIDER_REVISION,
                 device: str = "cpu", criteria: Mapping[str, str] | None = None,
                 instructions: str = TREC_INSTRUCTIONS, compute_cost_per_hour: float = 0.0,
                 max_length: int = 4096, engine: Any = None,
                 request_factory: Callable[[dict], Any] | None = None):
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.criteria = dict(TREC_CRITERIA if criteria is None else criteria)
        if not 2 <= len(self.criteria) <= 255:
            raise ValueError("Decider choice requests require 2 to 255 options")
        if not math.isfinite(compute_cost_per_hour) or compute_cost_per_hour < 0:
            raise ValueError("compute price must be nonnegative and finite")
        self.instructions = instructions
        self.compute_cost_per_hour = compute_cost_per_hour
        self.max_length = max_length
        self.engine = engine
        self.request_factory = request_factory
        self.usage_records: list[dict[str, Any]] = []
        self.metadata = {"model_id": model_id, "revision": revision, "device": device,
                         "criteria": dict(self.criteria), "instructions": instructions,
                         "confidence_definition": "maximum option probability",
                         "sdk_confidence_definition": "chance-adjusted choice confidence",
                         "adaptation": "zero-shot; no task-specific fitting or demonstrations"}

    def _record(self, operation: str, wall_ms: float, **extra: Any) -> None:
        cost = wall_ms / 3_600_000 * self.compute_cost_per_hour
        self.usage_records.append({"operation": operation, "items": 1, "wall_ms": wall_ms,
                                   "compute_ms": wall_ms, "deployment_compute_ms": wall_ms,
                                   "cost": cost, "deployment_cost": cost, **extra})

    def _load(self) -> None:
        if self.engine is not None and self.request_factory is not None:
            return
        try:
            from strands_decider.core import Request
            from strands_decider.decision import load_decision_engine
        except ImportError as exc:
            raise RuntimeError("Install strands-decider==0.4.0 in a separate environment; "
                               "this checkpoint requires the native decision engine, not AutoModelForSequenceClassification") from exc
        if self.request_factory is None:
            self.request_factory = Request.model_validate
        if self.engine is None:
            start = time.perf_counter()
            self.engine = load_decision_engine(self.model_id, revision=self.revision, device=self.device,
                                              max_length=self.max_length)
            self._record("decider_load", (time.perf_counter() - start) * 1000)
            if hasattr(self.engine, "describe"):
                self.metadata["engine"] = self.engine.describe()
            try:
                import importlib.metadata
                self.metadata["strands_decider_version"] = importlib.metadata.version("strands-decider")
            except importlib.metadata.PackageNotFoundError:
                pass

    def predict(self, examples: Sequence[Any]) -> list[Prediction]:
        self._load()
        predictions = []
        for example in examples:
            request = self.request_factory({"state": example.text,
                "questions": {"category": {"type": "choice", "instructions": self.instructions,
                                           "criteria": dict(self.criteria)}}})
            start = time.perf_counter()
            response = self.engine.evaluate(request)
            payload = response.model_dump(exclude_none=True) if hasattr(response, "model_dump") else response
            elapsed = (time.perf_counter() - start) * 1000
            answer = payload["answers"]["category"]
            probabilities = {key: float(value) for key, value in answer["probabilities"].items()}
            if set(probabilities) != set(self.criteria):
                raise ValueError("Decider returned a different label set")
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities.values()):
                raise ValueError("Decider returned invalid probabilities")
            # Official core.readout emits each option rounded to four decimals.
            # Its distribution may therefore differ from one by N * 0.00005.
            total = sum(probabilities.values())
            if total <= 0 or abs(total - 1.0) > len(probabilities) * 0.00005 + 1e-8:
                raise ValueError("Decider probabilities do not sum to one")
            label = answer["choice"]
            if label not in probabilities or probabilities[label] < max(probabilities.values()) - 1e-8:
                raise ValueError("Decider choice does not match its highest probability")
            probabilities = {key: value / total for key, value in probabilities.items()}
            self._record("decider_predict", elapsed, example_id=example.id,
                         native_confidence=answer.get("confidence"),
                         native_probability_sum=total,
                         input_tokens=payload.get("usage", {}).get("input_tokens", 0),
                         output_tokens=payload.get("usage", {}).get("output_tokens", 0))
            predictions.append(Prediction(example.id, label, probabilities[label], probabilities,
                                          f"{self.model_id}@{self.revision or 'local'}"))
        return predictions
