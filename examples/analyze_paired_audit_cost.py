"""Reanalyze frozen TREC replays for the course report.

No model fitting or API calls. The paired bootstrap samples question IDs and
retains their three request-order outcomes. It is descriptive for these 4,000
questions and three orders, not an independent-test confidence interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


SEEDS = (7, 19, 41)
POLICIES = ("confidence-a0", "mixed-a4", "mixed-a10", "random-a0")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=20000)
    args = parser.parse_args()
    repo = args.repo.resolve()
    summary_path = repo / "report" / "b_experiment_summary.json"
    gemma_path = repo / "report" / "gemma_online_summary.json"
    summary, gemma = read_json(summary_path), read_json(gemma_path)
    data: dict[str, dict[int, dict[str, tuple[int, int]]]] = {}
    sources = {}
    shared_ids = None
    for policy in POLICIES:
        data[policy] = {}
        for seed in SEEDS:
            path = repo / "results" / "b-campaign" / f"s{seed}-{policy}" / "events.json"
            truth_path = repo / "artifacts" / f"trec-s{seed}" / "scorer" / "truth.jsonl"
            truth = {row["id"]: row["label"] for row in
                     map(json.loads, truth_path.read_text().splitlines())}
            events = [row for row in read_json(path)["events"] if row["batch"] > 0]
            if len(events) != 4000 or len({row["example_id"] for row in events}) != 4000:
                raise ValueError(f"unexpected TREC stream size: {path}")
            outcomes = {row["example_id"]:
                        (int(row["prediction"] == truth[row["example_id"]]),
                         int(row["returned_answer"] == truth[row["example_id"]]))
                        for row in events}
            ids = set(outcomes)
            if shared_ids is None:
                shared_ids = ids
            elif ids != shared_ids:
                raise ValueError("paired request orders/policies have different IDs")
            data[policy][seed] = outcomes
            sources[str(path.relative_to(repo))] = digest(path)
    ids = sorted(shared_ids)
    by_policy = {}
    for policy in POLICIES:
        # One row per scored question; the three columns are paired orders.
        matrix = np.array([[data[policy][seed][item_id] for seed in SEEDS]
                           for item_id in ids], dtype=np.int8)
        by_policy[policy] = matrix
        observed = matrix.mean(axis=(0, 1))
        reported = summary["policies"][policy]["metrics"]
        for i, metric in enumerate(("student_accuracy_before_feedback", "returned_accuracy")):
            if not np.isclose(observed[i], reported[metric]["mean"], atol=1e-12):
                raise ValueError(f"reported mean mismatch: {policy} {metric}")

    rng = np.random.default_rng(20261208)
    comparisons = {}
    for policy in POLICIES[1:]:
        per_question = (by_policy[policy] - by_policy["confidence-a0"]).mean(axis=1)
        observed = per_question.mean(axis=0) * 100
        draws = np.empty((args.resamples, 2), dtype=float)
        for start in range(0, args.resamples, 250):
            end = min(start + 250, args.resamples)
            indices = rng.integers(0, len(ids), size=(end - start, len(ids)))
            draws[start:end] = per_question[indices].mean(axis=1) * 100
        intervals = np.percentile(draws, [2.5, 97.5], axis=0)
        comparisons[policy] = {
            name: {"delta_percentage_points": float(observed[i]),
                   "cluster_bootstrap_95_interval_pp": [float(intervals[0, i]),
                                                        float(intervals[1, i])]}
            for i, name in enumerate(("pre_feedback", "returned"))}

    main_gemma = next(row for row in gemma["policy_means"] if row["policy"] == "confidence")
    teacher_matched = gemma["teacher_baseline_token_fee_estimate_usd"]
    teacher_jit = main_gemma["teacher_cost_estimate_usd"]
    warmup_cost = sum(next(row for row in summary["run_details"]
                           if row["seed"] == seed and row["policy"] == "confidence-a0")
                      ["cost_curve"][0]["always_teacher_cost_usd"] for seed in SEEDS) / len(SEEDS)
    teacher_stream_only = teacher_matched - warmup_cost
    compute_s = (main_gemma["warmup_train_s"] + main_gemma["online_train_s"] +
                 main_gemma["inference_s"])
    hours = compute_s / 3600
    rates = (0.0, 0.5, 1.0, 1.25, 2.0)
    costs = [{"compute_usd_per_hour": rate,
              "jit_total_usd": teacher_jit + rate * hours,
              "saving_vs_matched_warmup_usd": teacher_matched - teacher_jit - rate * hours,
              "saving_vs_stream_only_usd": teacher_stream_only - teacher_jit - rate * hours}
             for rate in rates]
    report = {
        "scope": "new descriptive paired bootstrap and Gemma cost sensitivity; no new teacher calls",
        "source_sha256": {str(summary_path.relative_to(repo)): digest(summary_path),
                          str(gemma_path.relative_to(repo)): digest(gemma_path),
                          **sources},
        "bootstrap": {"unit": "question ID, retaining the three paired request-order results",
                      "questions": len(ids), "orders": list(SEEDS),
                      "resamples": args.resamples, "rng_seed": 20261208,
                      "comparisons_vs_40_uncertain": comparisons,
                      "interpretation": "conditional descriptive intervals for reused questions/orders"},
        "gemma_cost_sensitivity": {
            "teacher_matched_4200_usd": teacher_matched,
            "teacher_stream_only_4000_usd": teacher_stream_only,
            "teacher_warmup_200_usd_mean": warmup_cost,
            "jit_teacher_fee_1000_usd": teacher_jit,
            "compute_seconds_measured": compute_s,
            "max_compute_usd_per_hour_matched": (teacher_matched - teacher_jit) / hours,
            "max_compute_usd_per_hour_stream_only": (teacher_stream_only - teacher_jit) / hours,
            "rates": costs,
            "excluded": "model loading, idle capacity, cloud overhead, concurrency"}}
    coverage = {}
    for task, pattern, class_count in (
        ("trec", "results/b-campaign/s{seed}-confidence-a0/events.json", 6),
        ("banking77", "results/banking77/s{seed}-bge-audit3/events.json", 77),
    ):
        rows = []
        for seed in SEEDS:
            path = repo / pattern.format(seed=seed)
            sources[str(path.relative_to(repo))] = digest(path)
            events = read_json(path)["events"]
            warm = [event["teacher_label"] for event in events if event["batch"] == 0]
            stream = [event["teacher_label"] for event in events
                      if event["batch"] > 0 and event["teacher_label"] is not None]
            def counts(labels: list[str]) -> dict:
                values = sorted(Counter(labels).values())
                padded = sorted(values + [0] * (class_count - len(values)))
                return {"total_labels": len(labels), "covered_classes": len(values),
                        "min_per_class": padded[0],
                        "median_per_class": float(np.median(padded)),
                        "max_per_class": padded[-1]}
            rows.append({"seed": seed, "warmup": counts(warm),
                         "after_stream": counts(warm + stream)})
        coverage[task] = rows
    report["teacher_label_class_coverage"] = coverage
    report["source_sha256"].update(sources)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"comparisons": comparisons,
                      "gemma_cost_sensitivity": report["gemma_cost_sensitivity"]}, indent=2))


if __name__ == "__main__":
    main()
