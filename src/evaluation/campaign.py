"""Post-run, ground-truth-only analysis of the paired DeepSeek JIT campaign."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from src.data.trec import read_inputs
from src.teacher import ReplayTeacher


POLICY_NAMES = {
    "confidence-a0": "Confidence 40",
    "mixed-a4": "Audit 4 + fallback 36",
    "mixed-a10": "Audit 10 + fallback 30",
    "random-a0": "Random 40",
    "adaptive-a10": "Adaptive audit (max 10)",
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return values[math.ceil(fraction * len(values)) - 1]


def policy_key(entry: dict) -> str:
    policy = entry["policy"]
    return f"{policy['name']}-a{policy['audits']}"


def _component_costs(usage: list[dict], batch_count: int) -> list[float]:
    expected = ["embedding", "student_train"]
    expected += ["embedding", "student_predict", "embedding", "student_train"] * batch_count
    if [row["operation"] for row in usage] != expected:
        raise ValueError("unexpected student usage sequence; cannot place costs on batch boundaries")
    costs = [row["deployment_cost"] for row in usage]
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in costs):
        raise ValueError("invalid component deployment cost")
    return [sum(costs[:2])] + [sum(costs[2 + 4 * (i - 1):2 + 4 * i])
                              for i in range(1, batch_count + 1)]


def _break_even(curve: list[dict]) -> dict:
    cheaper = [row["deployment_cost_usd"] < row["always_teacher_cost_usd"]
               for row in curve]
    first = next((row["requests"] for row, yes in zip(curve[1:], cheaper[1:]) if yes), None)
    sustained = next((curve[i]["requests"] for i in range(1, len(curve))
                      if all(cheaper[i:])), None)
    # A first-batch slope projection, not a fitted economic forecast.
    startup = curve[0]["student_compute_cumulative_usd"]
    first_batch_saving = ((curve[1]["always_teacher_cost_usd"] - curve[0]["always_teacher_cost_usd"])
                          - (curve[1]["deployment_cost_usd"] - curve[0]["deployment_cost_usd"]))
    per_request = first_batch_saving / (curve[1]["requests"] - curve[0]["requests"])
    estimate = (curve[0]["requests"] + math.ceil(startup / per_request)
                if per_request > 0 else None)
    return {"first_cheaper_batch_boundary": first,
            "sustained_cheaper_batch_boundary_in_observed_horizon": sustained,
            "first_batch_slope_estimate_request": estimate,
            "first_batch_saving_usd_per_request": per_request,
            "definition": "strictly lower cumulative deployment cost; batches are atomic"}


def analyze_run(path: Path, dataset: Path, teacher_cache: Path, config: dict,
                entry: dict) -> dict:
    metrics, run, usage = (load(path / name) for name in
                           ("metrics.json", "events.json", "usage.json"))
    events = run["events"]
    batches = config["stream_size"] // config["batch_size"]
    if len(events) != config["warmup_size"] + config["stream_size"]:
        raise ValueError(f"wrong event count: {path}")
    truth = {row["id"]: row["label"] for row in
             map(json.loads, (dataset / "scorer" / "truth.jsonl").read_text().splitlines())}
    texts = {item.id: item.text for item in read_inputs(dataset / "inputs.jsonl")}
    if set(truth) != set(texts):
        raise ValueError("scorer IDs must match the input IDs")
    by_batch = defaultdict(list)
    for event in events:
        by_batch[event["batch"]].append(event)
    if set(by_batch) != set(range(batches + 1)):
        raise ValueError("missing batch")
    for batch in range(1, batches + 1):
        rows = by_batch[batch]
        if len(rows) != config["batch_size"] or sum(e["query_reason"] is not None for e in rows) != config["query_budget"]:
            raise ValueError("batch size or query budget mismatch")
    teacher = ReplayTeacher(teacher_cache)
    baseline = teacher.query(read_inputs(dataset / "inputs.jsonl"))
    baseline_costs = [sum(x.cost for x in baseline[:config["warmup_size"]])]
    for batch in range(1, batches + 1):
        stop = config["warmup_size"] + batch * config["batch_size"]
        baseline_costs.append(sum(x.cost for x in baseline[:stop]))
    component = _component_costs(usage, batches)
    curve = []
    teacher_cost, student_cost = 0.0, 0.0
    student_right, returned_right, scored = 0, 0, 0
    for batch in range(batches + 1):
        rows = by_batch[batch]
        teacher_cost += sum(e["teacher_cost"] for e in rows)
        student_cost += component[batch]
        if batch:
            scored += len(rows)
            student_right += sum(e["prediction"] == truth[e["example_id"]] for e in rows)
            returned_right += sum(e["returned_answer"] == truth[e["example_id"]] for e in rows)
        curve.append({"requests": config["warmup_size"] + batch * config["batch_size"],
                      "batch": batch, "deployment_cost_usd": teacher_cost + student_cost,
                      "always_teacher_cost_usd": baseline_costs[batch],
                      "teacher_cost_cumulative_usd": teacher_cost,
                      "student_compute_cumulative_usd": student_cost,
                      "student_accuracy_cumulative": student_right / scored if scored else None,
                      "returned_accuracy_cumulative": returned_right / scored if scored else None,
                      "student_accuracy_batch": metrics["student_accuracy_by_batch"].get(str(batch)) if batch else None,
                      "returned_accuracy_batch": metrics["returned_accuracy_by_batch"].get(str(batch)) if batch else None})
    if not math.isclose(curve[-1]["deployment_cost_usd"], metrics["deployment_total_usd"], abs_tol=1e-9):
        raise ValueError("cost curve does not reconcile with the run total")
    stream = [e for e in events if e["batch"] > 0]
    audits = [e for e in stream if e["query_reason"] == "audit"]
    query_latencies = [e["teacher_latency_ms"] for e in events if e["query_reason"] is not None]
    timings = run.get("batch_timings", [])
    if len(timings) != batches + 1:
        raise ValueError("missing per-batch replay wall timings")
    teacher_batch_sums = [sum(e["teacher_latency_ms"] for e in by_batch[i]
                              if e["query_reason"] is not None) for i in range(1, batches + 1)]
    teacher_batch_maxima = [max(e["teacher_latency_ms"] for e in by_batch[i]
                                if e["query_reason"] is not None) for i in range(1, batches + 1)]
    audit_cases = [{"id": e["example_id"], "text": texts[e["example_id"]],
                    "confidence": e["confidence"], "student": e["prediction"],
                    "teacher": e["teacher_label"], "truth": truth[e["example_id"]]}
                   for e in audits if e["prediction"] != truth[e["example_id"]]]
    return {"seed": entry["seed"], "policy_key": policy_key(entry),
            "directory": entry["directory"], "metrics": metrics,
            "curve": curve, "break_even": _break_even(curve),
            "always_teacher_stream_accuracy": sum(x.teacher_label == truth[x.id]
                                                    for x in baseline[config["warmup_size"]:]) / config["stream_size"],
            "audit_mean_confidence": mean(e["confidence"] for e in audits) if audits else None,
            "audit_median_confidence": median(e["confidence"] for e in audits) if audits else None,
            "audits_at_least_0_8": sum(e["confidence"] >= .8 for e in audits),
            "audit_teacher_errors": sum(e["teacher_label"] != truth[e["example_id"]] for e in audits),
            "audit_student_error_teacher_correct": sum(
                e["prediction"] != truth[e["example_id"]] and
                e["teacher_label"] == truth[e["example_id"]] for e in audits),
            "audit_student_correct_teacher_wrong": sum(
                e["prediction"] == truth[e["example_id"]] and
                e["teacher_label"] != truth[e["example_id"]] for e in audits),
            "audit_both_wrong": sum(
                e["prediction"] != truth[e["example_id"]] and
                e["teacher_label"] != truth[e["example_id"]] for e in audits),
            "audit_cases": audit_cases,
            "teacher_recorded_latency_p95_ms": percentile(query_latencies, .95),
            "batch_replay_wall_median_ms": median(t["total_replay_wall_ms"] for t in timings[1:]),
            "batch_replay_wall_p95_ms": percentile([t["total_replay_wall_ms"] for t in timings[1:]], .95),
            "teacher_serial_batch_latency_median_ms": median(teacher_batch_sums),
            "teacher_parallel_batch_max_median_ms": median(teacher_batch_maxima),
            "student_component_wall_ms": sum(u["wall_ms"] for u in usage),
            "stream": stream}


def _aggregate(rows: list[dict], key: str) -> dict:
    values = [row["metrics"][key] for row in rows]
    return {"mean": mean(values), "min": min(values), "max": max(values), "per_seed":
            {str(row["seed"]): row["metrics"][key] for row in rows}}


def _reliability(rows: list[dict]) -> list[dict]:
    bins = [[] for _ in range(10)]
    for row in rows:
        dataset = Path(row["dataset"])
        truth = {record["id"]: record["label"] for record in
                 map(json.loads, (dataset / "scorer" / "truth.jsonl").read_text().splitlines())}
        for event in row["stream"]:
            confidence = event["confidence"]
            bins[min(int(confidence * 10), 9)].append((confidence, event["prediction"] == truth[event["example_id"]]))
    return [{"count": len(b), "mean_confidence": mean(x for x, _ in b) if b else None,
             "accuracy": mean(y for _, y in b) if b else None} for b in bins]


def make_figures(rows: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row["policy_key"]].append(row)
    colors = {"confidence-a0": "#1f77b4", "mixed-a4": "#ff7f0e",
              "mixed-a10": "#2ca02c", "random-a0": "#d62728",
              "adaptive-a10": "#9467bd"}
    fig, ax = plt.subplots(figsize=(8, 5))
    for key, group in by_policy.items():
        x = range(1, len(group[0]["curve"]))
        y = [mean(r["curve"][i]["student_accuracy_batch"] for r in group) for i in x]
        ax.plot(list(x), y, label=POLICY_NAMES[key], color=colors[key])
    ax.set(xlabel="Scored batch (200 requests)", ylabel="Pre-feedback student accuracy",
           title="Learning across paired streams", ylim=(.4, .9))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "learning.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, group in by_policy.items():
        x = [point["requests"] for point in group[0]["curve"]]
        y = [mean(r["curve"][i]["deployment_cost_usd"] for r in group) for i in range(len(x))]
        ax.plot(x, y, label=POLICY_NAMES[key], color=colors[key])
    x = [point["requests"] for point in rows[0]["curve"]]
    baseline = [mean(r["curve"][i]["always_teacher_cost_usd"] for r in rows)
                for i in range(len(x))]
    ax.plot(x, baseline, label="Always DeepSeek", color="black", linestyle="--")
    ax.set(xlabel="Requests including warm-up", ylabel="Estimated deployment cost (USD)",
           title="Cumulative cost at batch boundaries")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "cost.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, group in by_policy.items():
        for row in group:
            points = row["curve"][1:]
            ax.plot([p["deployment_cost_usd"] for p in points],
                    [p["returned_accuracy_cumulative"] for p in points],
                    color=colors[key], alpha=.16)
        ax.scatter(mean(r["curve"][-1]["deployment_cost_usd"] for r in group),
                   mean(r["metrics"]["returned_accuracy"] for r in group),
                   color=colors[key], label=POLICY_NAMES[key], s=65)
    ax.scatter(mean(r["curve"][-1]["always_teacher_cost_usd"] for r in rows),
               mean(r["always_teacher_stream_accuracy"] for r in rows),
               marker="x", color="black", s=80, label="Always DeepSeek")
    ax.set(xlabel="Estimated deployment cost (USD)", ylabel="Cumulative returned accuracy",
           title="Cost and accuracy over the stream")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "cost_accuracy.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    for key, group in by_policy.items():
        bins = _reliability(group)
        xs = [b["mean_confidence"] for b in bins if b["count"]]
        ys = [b["accuracy"] for b in bins if b["count"]]
        ax.plot(xs, ys, marker="o", label=POLICY_NAMES[key], color=colors[key])
    ax.set(xlabel="Mean student confidence", ylabel="Empirical accuracy",
           title="Reliability on scored requests", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "calibration.png", dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key, group in by_policy.items():
        counts = range(199, 4000, 200)
        y = [mean(r["metrics"]["risk_coverage"][i]["risk"] for r in group)
             for i in counts]
        ax.plot([(i + 1) / 4000 for i in counts], y, label=POLICY_NAMES[key], color=colors[key])
    ax.set(xlabel="Student answer coverage (highest confidence first)", ylabel="Error rate",
           title="Risk versus coverage", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "risk_coverage.png", dpi=180); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=Path("results/b-campaign/campaign.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--summary", type=Path, default=Path("report/b_experiment_summary.json"))
    parser.add_argument("--figures", type=Path, default=Path("report/figures"))
    args = parser.parse_args()
    campaign = load(args.campaign)
    config = campaign["config"]
    rows = []
    for entry in campaign["runs"]:
        dataset = args.artifacts / f"trec-s{entry['seed']}"
        row = analyze_run(args.campaign.parent / entry["directory"], dataset,
                          args.teacher_cache, config, entry)
        row["dataset"] = str(dataset)
        rows.append(row)
    if len(rows) != len(config["order_seeds"]) * len(config["policies"]):
        raise ValueError("campaign is incomplete")
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row["policy_key"]].append(row)
    confidence = {row["seed"]: row for row in by_policy["confidence-a0"]}
    fields = ("student_accuracy_before_feedback", "returned_accuracy", "bypass_errors",
              "student_ece", "deployment_total_usd", "teacher_cost_including_warmup")
    policies = {}
    for key, group in by_policy.items():
        paired = {field: {str(row["seed"]): row["metrics"][field] - confidence[row["seed"]]["metrics"][field]
                          for row in group} for field in fields}
        policies[key] = {
            "name": POLICY_NAMES[key], "runs": len(group),
            "metrics": {field: _aggregate(group, field) for field in fields},
            "student_accuracy_by_class_mean": {
                label: mean(r["metrics"]["student_accuracy_by_class"][label] for r in group)
                for label in sorted(group[0]["metrics"]["student_accuracy_by_class"])},
            "paired_delta_vs_confidence": {field: {"mean": mean(values.values()), "per_seed": values}
                                            for field, values in paired.items()},
            "audit_count_total": sum(r["metrics"]["audit_count"] for r in group),
            "audit_student_errors_total": sum(r["metrics"]["audit_student_errors"] for r in group),
            "audit_teacher_disagreements_total": sum(r["metrics"]["audit_teacher_disagreements"] for r in group),
            "audit_teacher_errors_total": sum(r["audit_teacher_errors"] for r in group),
            "audit_student_error_teacher_correct_total": sum(
                r["audit_student_error_teacher_correct"] for r in group),
            "audit_student_correct_teacher_wrong_total": sum(
                r["audit_student_correct_teacher_wrong"] for r in group),
            "audit_both_wrong_total": sum(r["audit_both_wrong"] for r in group),
            "audits_at_least_0_8_total": sum(r["audits_at_least_0_8"] for r in group),
            "audit_mean_confidence": mean(r["audit_mean_confidence"] for r in group) if group[0]["audit_mean_confidence"] is not None else None,
            "break_even_per_seed": {str(r["seed"]): r["break_even"] for r in group},
            "teacher_recorded_latency_p95_ms_mean": mean(r["teacher_recorded_latency_p95_ms"] for r in group),
            "batch_replay_wall_median_ms_mean": mean(r["batch_replay_wall_median_ms"] for r in group),
            "teacher_serial_batch_latency_median_ms_mean": mean(
                r["teacher_serial_batch_latency_median_ms"] for r in group),
            "teacher_parallel_batch_max_median_ms_mean": mean(
                r["teacher_parallel_batch_max_median_ms"] for r in group),
            "reliability_bins": _reliability(group),
            "audit_error_examples": sorted((case for r in group for case in r["audit_cases"]),
                                           key=lambda case: -case["confidence"])[:8],
        }
    result = {"campaign_config_sha256": campaign["config_sha256"],
              "teacher_ledger_sha256": campaign["teacher_ledger_sha256"],
              "environment": {"python": campaign["python"], "packages": campaign["packages"],
                              "platform": campaign["platform"], "machine": campaign["machine"]},
              "run_count": len(rows), "seeds": config["order_seeds"],
              "teacher_stream_accuracy": mean(r["always_teacher_stream_accuracy"] for r in rows),
              "always_teacher_cost_usd_mean": mean(r["curve"][-1]["always_teacher_cost_usd"] for r in rows),
              "cost_note": "Independent deployment estimates; source annotation expenditure is separate. Compute valued at USD 0.10 per CPU hour.",
              "latency_note": "Batch wall timings measure offline replay; teacher latency is historical recorded API latency, not this run's network latency.",
              "policies": policies,
              "run_details": [{"seed": r["seed"], "policy": r["policy_key"],
                               "cost_curve": r["curve"], "break_even": r["break_even"],
                               "audit_mean_confidence": r["audit_mean_confidence"],
                               "audit_median_confidence": r["audit_median_confidence"],
                               "batch_replay_wall_median_ms": r["batch_replay_wall_median_ms"],
                               "batch_replay_wall_p95_ms": r["batch_replay_wall_p95_ms"]}
                              for r in rows]}
    save(args.summary, result)
    make_figures(rows, args.figures)
    print(f"Analyzed {len(rows)} paired runs; summary: {args.summary}; figures: {args.figures}")


if __name__ == "__main__":
    main()
