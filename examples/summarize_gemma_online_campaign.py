"""Score the complete online Gemma campaign and produce slide-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


POLICIES = ("confidence", "audit4", "audit10", "random")
SEEDS = (7, 19, 41)


def read(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--campaign", type=Path, required=True)
    args = p.parse_args()
    campaign = read(args.campaign / "campaign.json")
    if not campaign.get("complete") or len(campaign["runs"]) != 12:
        raise ValueError("campaign is incomplete")
    rows = []
    curves = defaultdict(list)
    risk_curves = []
    reliability = [[] for _ in range(10)]
    for policy in POLICIES:
        for seed in SEEDS:
            directory = args.campaign / f"s{seed}-{policy}"
            metrics = read(directory / "metrics.json")
            if policy == "confidence":
                risk_curves.append(metrics["risk_coverage"])
            run = read(directory / "events.json")
            timings = run["batch_timings"]
            stream = [x for x in run["events"] if x["batch"] > 0]
            truth = {x["id"]: x["label"] for x in map(
                json.loads, (args.repo / "artifacts" / f"trec-s{seed}" / "scorer" / "truth.jsonl").read_text().splitlines())}
            if policy == "confidence":
                for event in stream:
                    index = min(int(event["confidence"] * 10), 9)
                    reliability[index].append((event["confidence"],
                                               float(event["prediction"] == truth[event["example_id"]])))
            if len(stream) != 4000 or len(timings) != 21:
                raise ValueError("wrong run size")
            # Recompute key metrics from raw events and scorer truth.
            if abs(sum(x["returned_answer"] == truth[x["example_id"]] for x in stream) / 4000 - metrics["returned_accuracy"]) > 1e-12:
                raise ValueError("returned accuracy does not match raw events")
            if abs(sum(x["prediction"] == truth[x["example_id"]] for x in stream) / 4000 - metrics["student_accuracy_before_feedback"]) > 1e-12:
                raise ValueError("student accuracy does not match raw events")
            for batch in range(1, 21):
                e = [x for x in stream if x["batch"] == batch]
                if len(e) != 200 or sum(x["query_reason"] is not None for x in e) != 40:
                    raise ValueError("invalid fixed budget")
            row = {"seed": seed, "policy": policy,
                   "student_accuracy": metrics["student_accuracy_before_feedback"],
                   "returned_accuracy": metrics["returned_accuracy"],
                   "student_share": metrics["bypass_count"] / 4000,
                   "teacher_calls_including_warmup": metrics["warmup_queries"] + metrics["stream_queries"],
                   "teacher_cost_estimate_usd": metrics["teacher_cost_including_warmup"],
                   "bypass_errors": metrics["bypass_errors"],
                   "ece": metrics["student_ece"],
                   "online_train_s": metrics["gemma_training_seconds_online"],
                   "warmup_train_s": metrics["gemma_training_seconds_warmup_historical"],
                   "inference_s": metrics["gemma_inference_seconds"],
                   "replay_s": metrics["gemma_replay_wall_seconds"]}
            # A conditional affordability bound, not an AWS bill or measured USD total.
            saved_teacher_fee = 0.1817652 - row["teacher_cost_estimate_usd"]
            compute_seconds = row["warmup_train_s"] + row["online_train_s"] + row["inference_s"]
            row["teacher_fee_savings_usd"] = saved_teacher_fee
            row["extra_errors_vs_always_teacher"] = round(4000 * (0.86725 - row["returned_accuracy"]))
            row["max_compute_usd_per_hour_excluding_model_load"] = (
                saved_teacher_fee * 3600 / compute_seconds)
            rows.append(row)
            cumulative_correct = 0
            cumulative_student = 0
            cumulative_cost = sum(x["teacher_cost"] for x in run["events"] if x["batch"] == 0)
            cumulative_train = metrics["gemma_training_seconds_warmup_historical"]
            cumulative_infer = 0.0
            for batch in range(1, 21):
                e = [x for x in stream if x["batch"] == batch]
                cumulative_correct += sum(x["returned_answer"] == truth[x["example_id"]] for x in e)
                cumulative_student += sum(x["prediction"] == truth[x["example_id"]] for x in e)
                cumulative_cost += sum(x["teacher_cost"] for x in e)
                cumulative_train += timings[batch]["fit_ms"] / 1000
                cumulative_infer += timings[batch]["predict_ms"] / 1000
                curves[policy].append({"seed": seed, "batch": batch, "requests": batch * 200,
                                       "teacher_calls_total": 200 + batch * 40,
                                       "returned_accuracy": cumulative_correct / (batch * 200),
                                       "student_accuracy": cumulative_student / (batch * 200),
                                       "teacher_cost_estimate_usd": cumulative_cost,
                                       "train_s": cumulative_train, "inference_s": cumulative_infer})
    with (args.campaign / "per_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    averages = []
    for policy in POLICIES:
        subset = [r for r in rows if r["policy"] == policy]
        item = {"policy": policy}
        for key in rows[0]:
            if key in ("seed", "policy"):
                continue
            item[key] = mean(r[key] for r in subset)
            item[key + "_sd"] = stdev(r[key] for r in subset)
        averages.append(item)
    with (args.campaign / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=averages[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(averages)
    with (args.campaign / "cumulative_curves.csv").open("w", newline="") as f:
        all_curve_rows = [r for policy in POLICIES for r in curves[policy]]
        writer = csv.DictWriter(f, fieldnames=["policy"] + list(all_curve_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(dict(policy=policy, **r) for policy in POLICIES for r in curves[policy])
    # Controlled comparison to the older MiniLM LR campaign.
    old_names = {"confidence": "confidence-a0", "audit4": "mixed-a4",
                 "audit10": "mixed-a10", "random": "random-a0"}
    comparisons = []
    for policy in POLICIES:
        gemma = next(x for x in averages if x["policy"] == policy)
        old = [read(args.repo / "results" / "b-campaign" / f"s{seed}-{old_names[policy]}" / "metrics.json")
               for seed in SEEDS]
        comparisons.append({"policy": policy,
                            "gemma_student_accuracy": gemma["student_accuracy"],
                            "minilm_student_accuracy": mean(x["student_accuracy_before_feedback"] for x in old),
                            "gemma_returned_accuracy": gemma["returned_accuracy"],
                            "minilm_returned_accuracy": mean(x["returned_accuracy"] for x in old),
                            "same_teacher_calls": 1000, "same_student_share": 0.8})
    with (args.campaign / "gemma_vs_minilm.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0].keys(), lineterminator="\n")
        writer.writeheader(); writer.writerows(comparisons)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for policy, label in (("confidence", "Lowest confidence 40"),
                          ("audit4", "36 low + 4 audits"),
                          ("audit10", "30 low + 10 audits"),
                          ("random", "Random 40")):
        group = curves[policy]
        ax.plot(range(1, 21), [mean(x["returned_accuracy"] for x in group if x["batch"] == b)
                                  for b in range(1, 21)], label=label)
    ax.axhline(0.86725, color="black", linestyle="--", linewidth=1,
               label="Always teacher (86.725%)")
    ax.set(xlabel="Online batch (200 requests each)", ylabel="Cumulative returned accuracy",
           title="Gemma LoRA: causal batchwise JIT, three replay orders")
    ax.set_ylim(0.65, 0.9)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.campaign / "gemma_online_accuracy_curve.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.3, 4.0))
    coverage = [i / 20 for i in range(1, 21)]
    risk = [mean(curve[i * 200 - 1]["risk"] for curve in risk_curves)
            for i in range(1, 21)]
    ax.plot(coverage, risk, marker="o", color="#167d6a")
    ax.set(xlabel="Student coverage, highest confidence first",
           ylabel="Student error rate among accepted predictions",
           title="Gemma online JIT: risk versus coverage (three seeds)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, max(risk) * 1.15)
    fig.tight_layout()
    fig.savefig(args.campaign / "gemma_online_risk_coverage.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    nonempty = [bucket for bucket in reliability if bucket]
    ax.plot([mean(x[0] for x in bucket) for bucket in nonempty],
            [mean(x[1] for x in bucket) for bucket in nonempty],
            marker="o", color="#167d6a", label="Gemma raw softmax")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Mean predicted confidence", ylabel="Observed student accuracy",
           title="Gemma online confidence calibration")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
    fig.tight_layout()
    fig.savefig(args.campaign / "gemma_online_reliability.png", dpi=180)
    plt.close(fig)
    (args.campaign / "summary.json").write_text(json.dumps({"policy_means": averages,
        "comparison": comparisons, "teacher_baseline_accuracy": 0.86725,
        "teacher_baseline_token_fee_estimate_usd": 0.1817652,
        "cost_caveat": "teacher token fee estimated from historical ledger; Gemma compute measured in MPS seconds. Max hourly rate is a conditional full-horizon upper bound excluding model load, not an observed bill or break-even request number."}, indent=2) + "\n")
    for row in averages:
        print(f"{row['policy']}: student={row['student_accuracy']:.4%} final={row['returned_accuracy']:.4%} "
              f"teacher=${row['teacher_cost_estimate_usd']:.5f} train={row['online_train_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
