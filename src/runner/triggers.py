"""Causal training schedules based only on already released teacher feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .batch import Event


@dataclass
class PeriodicTrainingTrigger:
    """Fit at a fixed batch interval; skip the unused final-batch fit."""

    interval: int = 1

    def __post_init__(self) -> None:
        if type(self.interval) is not int or self.interval < 1:
            raise ValueError("interval must be a positive integer")

    def __call__(self, batch: int, events: Sequence[Event], pending: int,
                 remaining: int) -> bool:
        return remaining > 0 and batch % self.interval == 0 and pending > 0


@dataclass
class AuditDisagreementTrigger:
    """Fit when random audits disagree frequently, with a maximum wait.

    Only rows selected as random audits enter the estimate. Low-confidence
    fallbacks are deliberately excluded because their error rate is biased by
    selection. The decision is made after current teacher labels arrive and
    affects only subsequent batches. A maximum wait prevents indefinite staleness
    when audit samples are too few to show a signal.
    """

    disagreement_fraction: float = 0.4
    minimum_audits: int = 3
    max_wait_batches: int = 3
    _audit_count: int = 0
    _audit_disagreements: int = 0
    _batches_since_fit: int = 0

    def __post_init__(self) -> None:
        if (type(self.disagreement_fraction) is not float or
                not 0 < self.disagreement_fraction < 1 or
                type(self.minimum_audits) is not int or self.minimum_audits < 1 or
                type(self.max_wait_batches) is not int or self.max_wait_batches < 1):
            raise ValueError("invalid audit trigger parameters")

    def __call__(self, batch: int, events: Sequence[Event], pending: int,
                 remaining: int) -> bool:
        for event in events:
            if event.query_reason == "audit":
                if event.teacher_label is None or event.prediction is None:
                    raise ValueError("audit trigger requires released teacher and student labels")
                self._audit_count += 1
                self._audit_disagreements += event.prediction != event.teacher_label
        self._batches_since_fit += 1
        if remaining <= 0 or pending <= 0:
            return False
        enough_audits = self._audit_count >= self.minimum_audits
        drift = (enough_audits and
                 self._audit_disagreements / self._audit_count > self.disagreement_fraction)
        fit = drift or self._batches_since_fit >= self.max_wait_batches
        if fit:
            self._audit_count = self._audit_disagreements = self._batches_since_fit = 0
        return fit
