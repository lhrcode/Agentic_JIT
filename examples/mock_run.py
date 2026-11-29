"""Run B's policy, runner and scorer without network or paid teacher calls."""

import json
from dataclasses import dataclass
from pathlib import Path

from src.evaluation import evaluate
from src.evaluation.plots import save_figures
from src.policies import MixedAuditPolicy
from src.runner import BatchConfig, run_experiment


@dataclass(frozen=True)
class Example:
    id: int
    text: str


@dataclass(frozen=True)
class Prediction:
    id: int
    label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str


@dataclass(frozen=True)
class TeacherResult:
    id: int
    teacher_label: str
    input_tokens: int = 10
    output_tokens: int = 1
    cost: float = .01
    latency_ms: float = 100.0
    status: str = "ok"


class MockTeacher:
    def __init__(self, hidden_labels: dict[int, str]):
        self.hidden_labels = hidden_labels

    def query(self, examples):
        return [TeacherResult(item.id, self.hidden_labels[item.id]) for item in examples]


class MockStudent:
    def __init__(self):
        self.version = 0

    def fit(self, labeled_examples):
        self.version += 1
        return f"mock-v{self.version}"

    def predict(self, examples):
        confidence = {2: .55, 3: .95, 4: .65, 5: .85}
        return [Prediction(item.id, "ham", confidence[item.id],
                           {"ham": confidence[item.id], "spam": 1 - confidence[item.id]},
                           f"mock-v{self.version}") for item in examples]


def main() -> None:
    ground_truth = {0: "ham", 1: "spam", 2: "spam", 3: "ham", 4: "ham", 5: "spam"}
    examples = [Example(i, f"example-{i}") for i in range(6)]
    config = BatchConfig("mock-mixed-audit", seed=7, warmup_size=2, batch_size=2,
                         query_budget=1, audit_count=1)
    result = run_experiment(examples, config=config, student_factory=MockStudent,
                            teacher_factory=lambda: MockTeacher(ground_truth),
                            policy=MixedAuditPolicy(expected_batch_size=2))
    metrics = evaluate(result, ground_truth)
    output = Path("results/mock")
    output.mkdir(parents=True, exist_ok=True)
    (output / "events.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_figures(result, ground_truth, output)
    print(f"Wrote mock event log, metrics and figures to {output}")
    print(f"Pre-feedback student accuracy: {metrics['student_accuracy_before_feedback']:.2f}")
    print(f"Returned answer accuracy: {metrics['returned_accuracy']:.2f}")
    print(f"Bypass errors: {metrics['bypass_errors']}/{metrics['bypass_count']}")


if __name__ == "__main__":
    main()
