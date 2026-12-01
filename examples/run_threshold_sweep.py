"""Replay an exploratory threshold grid without new teacher API calls.

Every threshold starts with a fresh student and label gate. Changing a threshold
changes later training labels, so counterfactual routing cannot be inferred by
filtering a single existing run's confidence scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_run(path: Path, seed: int, threshold: float, config: dict) -> dict:
    payload = load(path)
    if payload.get("fixture_only") or payload["settings"]["threshold"] != threshold:
        raise ValueError("wrong threshold run artifact")
    summaries = {row["method"]: row for row in payload["summaries"]}
    runs = {row["method"]: row for row in payload["runs"]}
    if set(summaries) != {"always_teacher", "threshold_cascade"}:
        raise ValueError("threshold run must include exactly the paired reference and cascade")
    baseline, cascade = summaries["always_teacher"], summaries["threshold_cascade"]
    if any(row["scored_count"] != config["stream_size"] for row in (baseline, cascade)):
        raise ValueError("wrong scored request count")
    if cascade["bypass_count"] + cascade["stream_teacher_calls"] != config["stream_size"]:
        raise ValueError("routing count does not reconcile")
    if cascade["total_teacher_calls"] != cascade["stream_teacher_calls"] + config["warmup_size"]:
        raise ValueError("wrong warm-up teacher count")
    if [(e["id"], e["phase"]) for e in runs["always_teacher"]["events"]] != [
            (e["id"], e["phase"]) for e in runs["threshold_cascade"]["events"]]:
        raise ValueError("reference and cascade received different request order")
    if not (0 <= cascade["returned_accuracy"] <= 1 and
            0 <= cascade["student_accuracy_before_query"] <= 1):
        raise ValueError("invalid accuracy")
    usage = runs["threshold_cascade"]["usage"]
    teacher_cost = sum(row["deployment_cost"] for row in usage if row["operation"] == "teacher")
    warmup_teacher_cost = sum(row["deployment_cost"] for row in usage
                              if row["operation"] == "teacher" and row["phase"] == "warmup")
    warmup_compute_cost = sum(row["deployment_cost"] for row in usage
                              if row["operation"] != "teacher" and row["phase"] == "warmup")
    compute_cost = cascade["deployment_cost"] - teacher_cost
    if compute_cost < -1e-9:
        raise ValueError("deployment cost below teacher cost")
    return {
        "seed": seed, "threshold": threshold, "source": str(path), "sha256": digest(path),
        "student_handled": cascade["bypass_count"],
        "student_handled_fraction": cascade["bypass_count"] / config["stream_size"],
        "teacher_stream_calls": cascade["stream_teacher_calls"],
        "returned_accuracy": cascade["returned_accuracy"],
        "student_accuracy_before_query": cascade["student_accuracy_before_query"],
        "bypass_error_rate": cascade["bypass_error_rate"],
        "deployment_cost_usd": cascade["deployment_cost"],
        "teacher_api_cost_usd": teacher_cost,
        "student_compute_scenario_usd": compute_cost,
        "warmup_teacher_api_cost_usd": warmup_teacher_cost,
        "warmup_student_compute_scenario_usd": warmup_compute_cost,
        "always_teacher_accuracy": baseline["returned_accuracy"],
        "always_teacher_cost_usd": baseline["deployment_cost"],
        "break_even": cascade["break_even"],
    }


def plot(summary: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["means"]
    thresholds = [row["threshold"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)
    axes[0].plot([100 * row["student_handled_fraction"] for row in rows],
                 [100 * row["returned_accuracy"] for row in rows], "o-")
    axes[0].axhline(100 * rows[0]["always_teacher_accuracy"], color="black", ls="--",
                    label="Always teacher")
    axes[0].set(xlabel="Student-handled scored requests (%)", ylabel="Returned accuracy (%)")
    axes[0].legend()
    axes[1].plot([row["deployment_cost_usd"] for row in rows],
                 [100 * row["returned_accuracy"] for row in rows], "o-")
    axes[1].scatter([rows[0]["always_teacher_cost_usd"]],
                    [100 * rows[0]["always_teacher_accuracy"]], marker="x", color="black")
    axes[1].set(xlabel="Deployment estimate (USD, 4,200 requests)",
                ylabel="Returned accuracy (%)")
    axes[2].plot(thresholds, [100 * row["student_handled_fraction"] for row in rows], "o-")
    axes[2].set(xlabel="Student confidence threshold", ylabel="Student-handled requests (%)")
    for row in rows:
        axes[0].annotate(f"{row['threshold']:.2g}",
                         (100 * row["student_handled_fraction"], 100 * row["returned_accuracy"]),
                         xytext=(3, 3), textcoords="offset points", fontsize=8)
    for ax in axes:
        ax.grid(alpha=.25)
    fig.suptitle("Exploratory JIT threshold sweep (3 paired request orders)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/trec_threshold_sweep.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--results", type=Path, default=Path("results/threshold-sweep"))
    parser.add_argument("--summary", type=Path, default=Path("report/threshold_sweep_summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("report/figures/threshold_sweep.png"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load(args.config)
    if (config["schema_version"] != 1 or not config["thresholds"] or
            len(set(config["thresholds"])) != len(config["thresholds"]) or
            any(not 0 <= t <= 1 for t in config["thresholds"])):
        raise ValueError("invalid threshold sweep config")
    teacher_sha = digest(args.teacher_cache / "ledger.jsonl")
    rows = []
    for seed in config["order_seeds"]:
        dataset = args.artifacts / f"trec-s{seed}"
        if load(dataset / "manifest.json")["counts"]["stream"] != config["stream_size"]:
            raise ValueError("dataset manifest differs from sweep config")
        for threshold in config["thresholds"]:
            tag = f"s{seed}-t{int(round(threshold * 100)):03d}"
            output = args.results / f"{tag}.json"
            if not args.resume or not output.exists():
                output.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, "-m", "src.baselines",
                       "--warmup", str(dataset / "warmup.jsonl"),
                       "--stream", str(dataset / "stream.jsonl"),
                       "--truth", str(dataset / "scorer" / "truth.jsonl"),
                       "--teacher-cache", str(args.teacher_cache),
                       "--methods", "always_teacher", "threshold_cascade",
                       "--encoder", "minilm", "--offline",
                       "--embedding-cache", str(args.artifacts / "threshold-embeddings"),
                       "--retrain-every", str(config["retrain_every"]),
                       "--seed", str(seed), "--threshold", str(threshold),
                       "--compute-cost-per-hour", str(config["compute_usd_per_hour"]),
                       "--output", str(output)]
                env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
                with output.with_suffix(".log").open("w", encoding="utf-8") as log:
                    subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            row = summarize_run(output, seed, threshold, config)
            rows.append(row)
            print(f"{tag}: handled {row['student_handled']}, returned {row['returned_accuracy']:.4f}", flush=True)
    by_threshold = defaultdict(list)
    for row in rows:
        by_threshold[row["threshold"]].append(row)
    if any(len(group) != len(config["order_seeds"]) for group in by_threshold.values()):
        raise ValueError("incomplete threshold grid")
    fields = ("student_handled", "student_handled_fraction", "teacher_stream_calls",
              "returned_accuracy", "student_accuracy_before_query", "bypass_error_rate",
              "deployment_cost_usd", "teacher_api_cost_usd", "student_compute_scenario_usd",
              "warmup_teacher_api_cost_usd", "warmup_student_compute_scenario_usd",
              "always_teacher_accuracy", "always_teacher_cost_usd")
    means = [{"threshold": threshold,
              **{field: mean(row[field] for row in group) for field in fields}}
             for threshold, group in sorted(by_threshold.items())]
    result = {"config": config, "config_sha256": digest(args.config),
              "teacher_ledger_sha256": teacher_sha, "run_count": len(rows),
              "physical_teacher_api_calls_during_replay": 0,
              "selection_note": "No threshold is selected by scored-stream outcomes; grid is exploratory.",
              "means": means, "runs": rows}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(result, args.figure)


if __name__ == "__main__":
    main()
