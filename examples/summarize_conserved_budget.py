"""Verify same-total-budget Banking77 adaptive query runs against fixed audit3."""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path


SEEDS = (7, 19, 41)
ENCODERS = ("bge", "minilm")


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_batch(rows):
    return [(row["example_id"], row["prediction"], row["confidence"],
             row["query_reason"]) for row in rows if row["batch"] == 1]


def main() -> None:
    per_order = []
    for encoder in ENCODERS:
        for seed in SEEDS:
            fixed_dir = Path(f"results/banking77/s{seed}-{encoder}-audit3")
            adaptive_dir = Path(f"results/banking77-conserved/s{seed}-{encoder}")
            fixed, adaptive = [read(folder / "metrics.json") for folder in (fixed_dir, adaptive_dir)]
            fixed_events, adaptive_events = [read(folder / "events.json")["events"]
                                             for folder in (fixed_dir, adaptive_dir)]
            trace = read(adaptive_dir / "budget_trace.json")
            fixed_manifest, adaptive_manifest = [read(folder / "manifest.json")
                                                 for folder in (fixed_dir, adaptive_dir)]
            quotas = [row["query_count"] for row in trace]
            actual = [sum(row["teacher_label"] is not None for row in adaptive_events
                          if row["batch"] == batch) for batch in range(1, 11)]
            if (len(trace) != 10 or sum(quotas) != 300 or quotas != actual or
                    fixed["stream_queries"] != adaptive["stream_queries"] != 300 or
                    fixed["warmup_queries"] != adaptive["warmup_queries"] != 385 or
                    first_batch(fixed_events) != first_batch(adaptive_events) or
                    fixed_manifest["teacher_ledger_sha256"] != adaptive_manifest["teacher_ledger_sha256"]):
                raise ValueError(f"matched replay or budget mismatch: {encoder} seed {seed}")
            per_order.append({
                "encoder": encoder, "seed": seed, "teacher_calls_including_warmup": 685,
                "fixed_returned_accuracy": fixed["returned_accuracy"],
                "adaptive_returned_accuracy": adaptive["returned_accuracy"],
                "fixed_student_pre_feedback": fixed["student_accuracy_before_feedback"],
                "adaptive_student_pre_feedback": adaptive["student_accuracy_before_feedback"],
                "fixed_teacher_fee_replay_usd": fixed["teacher_cost_including_warmup"],
                "adaptive_teacher_fee_replay_usd": adaptive["teacher_cost_including_warmup"],
                "adaptive_quotas": quotas,
                "adaptive_events_sha256": digest(adaptive_dir / "events.json"),
                "adaptive_budget_trace_sha256": digest(adaptive_dir / "budget_trace.json"),
            })
    means = {}
    for encoder in ENCODERS:
        rows = [row for row in per_order if row["encoder"] == encoder]
        means[encoder] = {
            key: {"mean": statistics.mean(row[key] for row in rows),
                  "sd_across_orders": statistics.stdev(row[key] for row in rows)}
            for key in ("fixed_returned_accuracy", "adaptive_returned_accuracy",
                        "fixed_student_pre_feedback", "adaptive_student_pre_feedback",
                        "fixed_teacher_fee_replay_usd", "adaptive_teacher_fee_replay_usd")
        }
    output = {
        "scope": "exploratory causal Banking77 variable per-batch quota, same total teacher calls",
        "policy": "3 random audits; quotient of recent-3 and cumulative smoothed teacher disagreement; per-batch cap 60; exact stream budget 300",
        "teacher_disagreement_is_not_ground_truth_error": True,
        "per_order": per_order, "means": means,
    }
    path = Path("report/banking77_conserved_budget_summary.json")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
