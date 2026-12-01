"""Shared values at the boundary between the runtime, query policies and scorer."""
from dataclasses import dataclass
from typing import Literal, Mapping


@dataclass(frozen=True)
class Example:
    id: str
    text: str


@dataclass(frozen=True)
class Prediction:
    id: str
    label: str
    confidence: float
    probabilities: Mapping[str, float]
    model_version: str


@dataclass(frozen=True)
class Selection:
    id: str
    reason: Literal["fallback", "audit", "random"]


@dataclass(frozen=True)
class TeacherResult:
    id: str
    teacher_label: str
    input_tokens: int
    output_tokens: int
    cost: float
    latency_ms: float
    status: str = "ok"
