"""Minimal figures for a reproducible B-side mock or replay run."""

from pathlib import Path
from typing import Hashable, Mapping

from src.evaluation.metrics import evaluate
from src.runner.batch import ExperimentResult


def save_figures(result: ExperimentResult, truth: Mapping[Hashable, str], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(result, truth)
    batches = list(metrics["student_accuracy_by_batch"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(batches, [metrics["student_accuracy_by_batch"][n] for n in batches],
            marker="o", label="Student before feedback")
    ax.plot(batches, [metrics["returned_accuracy_by_batch"][n] for n in batches],
            marker="s", label="Returned answer")
    ax.set(xlabel="Batch", ylabel="Accuracy", ylim=(0, 1), title="Learning over batches")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning.png", dpi=160)
    plt.close(fig)

    calls, costs = [], []
    running = 0.0
    for n, event in enumerate(result.events, start=1):
        running += event.teacher_cost
        calls.append(n)
        costs.append(running)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(calls, costs)
    ax.set(xlabel="Requests including warm-up", ylabel="Teacher cost", title="Cumulative teacher cost")
    fig.tight_layout()
    fig.savefig(output_dir / "teacher_cost.png", dpi=160)
    plt.close(fig)

    points = metrics["risk_coverage"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([point["coverage"] for point in points], [point["risk"] for point in points])
    ax.set(xlabel="Student coverage", ylabel="Student error rate", xlim=(0, 1), ylim=(0, 1),
           title="Risk versus coverage")
    fig.tight_layout()
    fig.savefig(output_dir / "risk_coverage.png", dpi=160)
    plt.close(fig)
