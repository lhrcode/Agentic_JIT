"""Audit equal-total-budget TREC Gemma LoRA replay against fixed audit4 runs."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path


SEEDS = (7, 19, 41)


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows]
    return {"mean": statistics.mean(values), "sd_across_orders": statistics.stdev(values)}


def main() -> None:
    with Path("report/gemma_online_per_seed.csv").open(newline="") as source:
        fixed_csv = {int(row["seed"]): row for row in csv.DictReader(source)
                     if row["policy"] == "audit4"}
    if set(fixed_csv) != set(SEEDS):
        raise ValueError("the three fixed audit4 comparisons are required")
    per_order = []
    ledgers = set()
    for seed in SEEDS:
        folder = Path(f"results/trec-gemma-conserved/s{seed}")
        metrics = read(folder / "metrics.json")
        events = read(folder / "events.json")["events"]
        trace = read(folder / "budget_trace.json")
        manifest = read(folder / "manifest.json")
        truth = {row["id"]: row["label"] for row in
                 map(json.loads, Path(f"artifacts/trec-s{seed}/scorer/truth.jsonl").read_text().splitlines())}
        scored = [row for row in events if row["batch"] > 0]
        quotas = [row["query_count"] for row in trace]
        observed = [sum(row["teacher_label"] is not None for row in scored
                        if row["batch"] == batch) for batch in range(1, 21)]
        audits = [sum(row["query_reason"] == "audit" for row in scored
                      if row["batch"] == batch) for batch in range(1, 21)]
        returned = sum(row["returned_answer"] == truth[row["example_id"]]
                       for row in scored) / len(scored)
        if (len(scored) != 4000 or len(trace) != 20 or sum(quotas) != 800 or
                quotas != observed or audits != [4] * 20 or
                metrics["warmup_queries"] != 200 or metrics["stream_queries"] != 800 or
                abs(returned - metrics["returned_accuracy"]) > 1e-12 or
                metrics["online_retraining_count"] != 20 or
                manifest["stream_teacher_budget"] != 800):
            raise ValueError(f"invalid adaptive Gemma replay for seed {seed}")
        ledgers.add(manifest["teacher_ledger_sha256"])
        fixed = fixed_csv[seed]
        if int(fixed["teacher_calls_including_warmup"]) != 1000:
            raise ValueError("fixed baseline used a different teacher budget")
        per_order.append({
            "seed": seed, "teacher_calls_including_warmup": 1000,
            "fixed_returned_accuracy": float(fixed["returned_accuracy"]),
            "adaptive_returned_accuracy": returned,
            "fixed_student_pre_feedback": float(fixed["student_accuracy"]),
            "adaptive_student_pre_feedback": metrics["student_accuracy_before_feedback"],
            "fixed_teacher_fee_replay_usd": float(fixed["teacher_cost_estimate_usd"]),
            "adaptive_teacher_fee_replay_usd": metrics["teacher_cost_including_warmup"],
            "fixed_online_training_seconds": float(fixed["online_train_s"]),
            "adaptive_online_training_seconds": metrics["gemma_training_seconds_online"],
            "adaptive_quotas": quotas,
            "adaptive_events_sha256": digest(folder / "events.json"),
            "adaptive_budget_trace_sha256": digest(folder / "budget_trace.json"),
        })
    if len(ledgers) != 1:
        raise ValueError("teacher ledger differs between orders")
    means = {key: aggregate(per_order, key) for key in (
        "fixed_returned_accuracy", "adaptive_returned_accuracy",
        "fixed_student_pre_feedback", "adaptive_student_pre_feedback",
        "fixed_teacher_fee_replay_usd", "adaptive_teacher_fee_replay_usd",
        "fixed_online_training_seconds", "adaptive_online_training_seconds")}
    output = {
        "scope": "exploratory equal-total-budget TREC Gemma LoRA query-allocation replay",
        "teacher_ledger_sha256": next(iter(ledgers)),
        "same_stream_total_queries": 800,
        "same_random_audits_per_batch": 4,
        "adaptive_rule": "recent-three/cumulative Beta(1,3)-smoothed audit disagreement ratio, cap 80",
        "per_order": per_order, "means": means,
    }
    path = Path("report/trec_gemma_conserved_budget_summary.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
