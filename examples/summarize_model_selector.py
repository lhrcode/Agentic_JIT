"""Verify causal selector traces and summarize TREC/Banking77 pilot results."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np


def read(path: Path):
    return json.loads(path.read_text())


def check_run(directory: Path, *, warmup: int, stream: int, budget: int,
              batches: int, development: int) -> dict:
    metrics = read(directory / "metrics.json")
    run = read(directory / "events.json")
    trace = read(directory / "selection_trace.json")
    manifest = read(directory / "manifest.json")
    if (len(run["events"]) != warmup + stream or len(trace) != batches + 1 or
            metrics["warmup_queries"] != warmup or metrics["stream_queries"] != budget or
            metrics["selection_validation_teacher_calls"] != development or
            manifest["physical_teacher_api_calls_during_replay"] != 0):
        raise ValueError(f"invalid run size or budget: {directory}")
    if any(row["training_labels"] != warmup + i * (budget // batches)
           for i, row in enumerate(trace)):
        raise ValueError(f"training label count differs from fixed budget: {directory}")
    choices = [row["selected"] for row in trace[:-1]]
    if dict(Counter(choices)) != metrics["selected_batches"]:
        raise ValueError(f"selection count mismatch: {directory}")
    for batch in range(1, batches + 1):
        selected = trace[batch - 1]
        version = next(row["version"] for row in selected["candidates"]
                       if row["name"] == selected["selected"])
        events = [event for event in run["events"] if event["batch"] == batch]
        if len(events) != stream // batches or any(event["model_version"] != version for event in events):
            raise ValueError(f"batch {batch} did not use the chosen model: {directory}")
    return metrics


def paired_item_bootstrap(repo: Path, family: str) -> dict:
    """Resample 1,540 distinct questions, keeping all three order outcomes together."""
    truth = {row["id"]: row["label"] for row in
             map(json.loads, (repo / "artifacts" / "banking77" / "scorer" /
                              "stream.jsonl").read_text().splitlines())}
    per_id = {uid: [] for uid in truth}
    for seed in (7, 19, 41):
        auto = read(repo / "results" / "banking77-auto-selector" / f"s{seed}" / "events.json")
        fixed = read(repo / "results" / "banking77" /
                     f"s{seed}-{family}-audit3" / "events.json")
        auto_rows = {row["example_id"]: row for row in auto["events"] if row["batch"] > 0}
        fixed_rows = {row["example_id"]: row for row in fixed["events"] if row["batch"] > 0}
        if set(auto_rows) != set(truth) or set(fixed_rows) != set(truth):
            raise ValueError("paired selector and fixed run have different scored IDs")
        for uid, label in truth.items():
            per_id[uid].append(int(auto_rows[uid]["returned_answer"] == label) -
                               int(fixed_rows[uid]["returned_answer"] == label))
    values = np.array([mean(per_id[uid]) for uid in sorted(per_id)], dtype=np.float64)
    rng = np.random.default_rng(269)
    draws = []
    for _ in range(10):
        indices = rng.integers(0, len(values), size=(500, len(values)))
        draws.extend(values[indices].mean(axis=1).tolist())
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean_accuracy_delta_pp": float(values.mean() * 100),
            "item_cluster_bootstrap_95pct_interval_pp": [float(low * 100), float(high * 100)],
            "distinct_scored_questions": len(values), "bootstrap_draws": len(draws),
            "note": "descriptive interval conditional on these models/orders; not an independent new-stream guarantee"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("report/model_selector_summary.json"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    baseline = {int(row["seed"]): row for row in csv.DictReader(
        (repo / "report" / "gemma_online_per_seed.csv").open())
        if row["policy"] == "confidence"}
    trec = []
    for seed in (7, 19, 41):
        directory = repo / "results" / "gemma-auto-selector" / f"s{seed}"
        metrics = check_run(directory, warmup=200, stream=4000, budget=800,
                            batches=20, development=72)
        row = {
            "seed": seed,
            "returned_accuracy": metrics["returned_accuracy"],
            "student_accuracy_before_feedback": metrics["student_accuracy_before_feedback"],
            "fixed_gemma_returned_accuracy": float(baseline[seed]["returned_accuracy"]),
            "selected_batches": metrics["selected_batches"],
            "teacher_calls_including_warmup": 1000,
            "extra_development_teacher_calls": 72,
            "extra_development_teacher_fee_usd": metrics["selection_validation_teacher_cost_usd"],
            "replay_seconds": metrics["gemma_and_lr_selection_replay_seconds"],
            "fixed_gemma_replay_seconds": float(baseline[seed]["replay_s"]),
        }
        row["accuracy_delta_vs_fixed_gemma"] = (row["returned_accuracy"] -
                                                  row["fixed_gemma_returned_accuracy"])
        trec.append(row)
    banking_rows = []
    for seed in (7, 19, 41):
        banking_dir = repo / "results" / "banking77-auto-selector" / f"s{seed}"
        banking = check_run(banking_dir, warmup=385, stream=1540, budget=300,
                            batches=10, development=154)
        fixed = {
            name: read(repo / path)["returned_accuracy"] for name, path in {
                "minilm_balanced": Path(f"results/banking77/s{seed}-minilm-audit3/metrics.json"),
                "bge_balanced": Path(f"results/banking77/s{seed}-bge-audit3/metrics.json"),
                "gemma_lora": Path(f"results/banking77-gemma/s{seed}-every/metrics.json"),
            }.items()}
        banking_rows.append({
            "seed": seed,
            "returned_accuracy": banking["returned_accuracy"],
            "student_accuracy_before_feedback": banking["student_accuracy_before_feedback"],
            "selected_batches": banking["selected_batches"],
            "fixed_returned_accuracy": fixed,
            "teacher_calls_including_warmup": 685,
            "extra_development_teacher_calls": 154,
            "extra_development_teacher_fee_usd": banking["selection_validation_teacher_cost_usd"],
            "replay_seconds": banking["gemma_and_lr_selection_replay_seconds"],
        })
    banking_counts = Counter()
    for row in banking_rows:
        banking_counts.update(row["selected_batches"])
    result = {
        "scope": "exploratory online model selection; three paired request orders per task",
        "teacher_api_calls_during_replay": 0,
        "selection_rule": "each batch train all candidates on cumulative released teacher labels; select next batch by independent development teacher agreement, macro F1, then LR tie break",
        "trec": {
            "per_seed": trec,
            "mean_returned_accuracy": mean(row["returned_accuracy"] for row in trec),
            "mean_fixed_gemma_returned_accuracy": mean(row["fixed_gemma_returned_accuracy"] for row in trec),
            "mean_delta_vs_fixed_gemma": mean(row["accuracy_delta_vs_fixed_gemma"] for row in trec),
            "mean_student_accuracy_before_feedback": mean(row["student_accuracy_before_feedback"] for row in trec),
            "mean_replay_seconds": mean(row["replay_seconds"] for row in trec),
            "mean_fixed_gemma_replay_seconds": mean(row["fixed_gemma_replay_seconds"] for row in trec),
        },
        "banking77": {
            "per_seed": banking_rows,
            "mean_returned_accuracy": mean(row["returned_accuracy"] for row in banking_rows),
            "mean_student_accuracy_before_feedback": mean(
                row["student_accuracy_before_feedback"] for row in banking_rows),
            "mean_fixed_returned_accuracy": {
                name: mean(row["fixed_returned_accuracy"][name] for row in banking_rows)
                for name in ("minilm_balanced", "bge_balanced", "gemma_lora")},
            "selected_batches_total": dict(banking_counts),
            "mean_replay_seconds": mean(row["replay_seconds"] for row in banking_rows),
            "paired_item_bootstrap": {
                family: paired_item_bootstrap(repo, family)
                for family in ("minilm", "bge")},
        },
        "limits": [
            "Each task's three orders reuse the same scored questions rather than independent new streams.",
            "Development teacher agreement is a noisy proxy for ground-truth accuracy.",
            "All-candidate fit/inference time is included in replay wall time, not priced as cloud GPU dollars.",
        ],
    }
    target = args.out if args.out.is_absolute() else repo / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"trec_mean": result["trec"]["mean_returned_accuracy"],
                      "trec_mean_delta": result["trec"]["mean_delta_vs_fixed_gemma"],
                      "banking77_mean": result["banking77"]["mean_returned_accuracy"]}))


if __name__ == "__main__":
    main()
