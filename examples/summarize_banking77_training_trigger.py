"""Verify matched Banking77 training schedules and write compact results."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


SEEDS = (7, 19, 41)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pair(base: Path, seed: int, *, infix: str = "") -> dict:
    runs = {}
    for trigger in ("every", "audit"):
        folder = base / f"s{seed}{infix}-{trigger}"
        metrics = json.loads((folder / "metrics.json").read_text())
        replay = json.loads((folder / "events.json").read_text())
        manifest = json.loads((folder / "manifest.json").read_text())
        if (metrics["warmup_queries"] != 385 or metrics["stream_queries"] != 300 or
                metrics["online_retraining_count"] != len(replay["training_events"]) - 1):
            raise ValueError(f"invalid teacher or training count in {folder}")
        first = [(row["example_id"], row["prediction"], row["confidence"],
                  row["query_reason"]) for row in replay["events"] if row["batch"] == 1]
        if len(first) != 154:
            raise ValueError("missing first batch")
        runs[trigger] = {"metrics": metrics, "manifest": manifest,
                         "first_batch": first, "events_sha256": digest(folder / "events.json")}
    if runs["every"]["first_batch"] != runs["audit"]["first_batch"]:
        raise ValueError("matched training schedules differ before feedback")
    if runs["every"]["manifest"]["teacher_ledger_sha256"] != runs["audit"]["manifest"]["teacher_ledger_sha256"]:
        raise ValueError("teacher ledgers differ")
    return runs


def compact(run: dict) -> dict:
    metrics = run["metrics"]
    return {
        "returned_accuracy": metrics["returned_accuracy"],
        "student_accuracy_before_feedback": metrics["student_accuracy_before_feedback"],
        "teacher_calls_including_warmup": 685,
        "online_retraining_count": metrics["online_retraining_count"],
        "teacher_cost_replay_usd": metrics["teacher_cost_including_warmup"],
        "events_sha256": run["events_sha256"],
    }


def main() -> None:
    bge = {}
    for seed in SEEDS:
        runs = load_pair(Path("results/banking77-dynamic"), seed, infix="-bge")
        bge[str(seed)] = {trigger: compact(run) for trigger, run in runs.items()}
        for trigger, run in runs.items():
            bge[str(seed)][trigger]["student_compute_seconds"] = run["metrics"]["student_deployment_compute_seconds"]
            bge[str(seed)][trigger]["student_training_seconds"] = run["metrics"]["student_compute_seconds_by_operation"]["student_train"]
    bge_mean = {}
    for trigger in ("every", "audit"):
        rows = [bge[str(seed)][trigger] for seed in SEEDS]
        bge_mean[trigger] = {
            name: statistics.mean(row[name] for row in rows)
            for name in ("returned_accuracy", "student_accuracy_before_feedback",
                         "online_retraining_count", "student_compute_seconds", "student_training_seconds")
        }
        bge_mean[trigger]["returned_accuracy_sd_across_orders"] = statistics.stdev(
            row["returned_accuracy"] for row in rows)
    gemma = {}
    for seed in SEEDS:
        runs = load_pair(Path("results/banking77-gemma"), seed)
        gemma[str(seed)] = {}
        for trigger, run in runs.items():
            gemma[str(seed)][trigger] = compact(run)
            gemma[str(seed)][trigger].update({
                "warmup_training_seconds": run["metrics"]["warmup_training_seconds"],
                "online_training_seconds": run["metrics"]["online_training_seconds"],
                "stream_inference_seconds": run["metrics"]["stream_inference_seconds"],
                "warmup_adapter_sha256": run["manifest"]["warmup_adapter_sha256"],
            })
        if (gemma[str(seed)]["every"]["warmup_adapter_sha256"] !=
                gemma[str(seed)]["audit"]["warmup_adapter_sha256"]):
            raise ValueError(f"Gemma warmup adapters differ for seed {seed}")
    gemma_mean = {}
    for trigger in ("every", "audit"):
        rows = [gemma[str(seed)][trigger] for seed in SEEDS]
        gemma_mean[trigger] = {
            name: statistics.mean(row[name] for row in rows)
            for name in ("returned_accuracy", "student_accuracy_before_feedback",
                         "online_retraining_count", "warmup_training_seconds",
                         "online_training_seconds", "stream_inference_seconds")
        }
        gemma_mean[trigger]["returned_accuracy_sd_across_orders"] = statistics.stdev(
            row["returned_accuracy"] for row in rows)
    result = {
        "scope": "exploratory training-frequency comparison; BGE and Gemma each use three paired request orders",
        "trigger": {"audit_disagreement_fraction": 0.4, "minimum_random_audits": 3,
                    "maximum_wait_batches": 3, "end_of_stream_fit_skipped": True},
        "routing": "27 lowest-confidence + 3 random audits per 154 requests; 30 teacher calls per batch",
        "training_data": "only cumulative released teacher labels; no student pseudo-labels",
        "bge_per_order": bge,
        "bge_means": bge_mean,
        "gemma_per_order": gemma,
        "gemma_means": gemma_mean,
        "interpretation": "audit trigger saves fits but does not improve accuracy; Gemma 77-class result is much worse than BGE",
    }
    path = Path("report/banking77_training_trigger_summary.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"bge_means": bge_mean, "gemma_means": gemma_mean}, indent=2))


if __name__ == "__main__":
    main()
