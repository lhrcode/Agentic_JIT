"""Reprice observed JIT runs for error loss and illustrative owned hardware.

The observed 4,200-request error-loss calculation uses recorded deployment
costs. The future-volume owned-hardware scenario instead removes the CPU-hour
valuation and replaces it with reserved depreciation plus active electricity.
It assumes stationary teacher-token mix, query fractions and accuracy; it is
not a measurement or a forecast of an adaptive stream beyond the observed run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware_daily_usd(scenario: dict) -> float:
    purchase, residual = scenario["purchase_usd"], scenario["residual_usd"]
    years, share = scenario["useful_life_years"], scenario["service_share"]
    if not (purchase >= residual >= 0 and years > 0 and 0 <= share <= 1):
        raise ValueError("invalid hardware depreciation assumptions")
    return (purchase - residual) / (365 * years) * share


def energy_usd(cpu_seconds: float, scenario: dict) -> float:
    watts, tariff = scenario["incremental_active_watts"], scenario["electricity_usd_per_kwh"]
    if cpu_seconds < 0 or watts < 0 or tariff < 0:
        raise ValueError("invalid energy assumptions")
    return cpu_seconds * watts / 3_600_000 * tariff


def scenario_net(method: dict, requests_per_day: int, days: int, scenario: dict,
                 error_loss: float = 0.0) -> dict:
    """Compare identical warm-up + future scored requests over a fixed horizon."""
    if requests_per_day < 0 or days <= 0 or error_loss < 0:
        raise ValueError("invalid scenario horizon or error loss")
    future = requests_per_day * days
    reference = method["reference_warmup_teacher_usd"] + future * method["reference_stream_teacher_usd_per_request"]
    api = method["warmup_teacher_usd"] + future * method["stream_teacher_usd_per_request"]
    seconds = method["warmup_student_cpu_seconds"] + future * method["stream_student_cpu_seconds_per_request"]
    depreciation = hardware_daily_usd(scenario) * days
    electricity = energy_usd(seconds, scenario)
    extra_errors = future * (method["reference_accuracy"] - method["returned_accuracy"])
    net = reference - api - depreciation - electricity - extra_errors * error_loss
    return {"daily_requests": requests_per_day, "horizon_days": days,
            "future_requests": future, "reference_api_usd": reference,
            "method_api_usd": api, "allocated_depreciation_usd": depreciation,
            "incremental_electricity_usd": electricity,
            "additional_errors_estimate": extra_errors,
            "assumed_loss_per_additional_error_usd": error_loss,
            "net_benefit_usd": net}


def _threshold_methods(payload: dict) -> list[dict]:
    result = []
    cpu_usd_per_hour = payload["config"]["compute_usd_per_hour"]
    if cpu_usd_per_hour <= 0:
        raise ValueError("threshold sweep requires a positive CPU valuation")
    for row in payload["means"]:
        if row["student_compute_scenario_usd"] < row["warmup_student_compute_scenario_usd"]:
            raise ValueError("student compute cost is below warm-up compute")
        result.append({
            "name": f"threshold-{row['threshold']}", "source": "threshold sweep",
            "returned_accuracy": row["returned_accuracy"],
            "reference_accuracy": row["always_teacher_accuracy"],
            "observed_deployment_usd": row["deployment_cost_usd"],
            "observed_reference_usd": row["always_teacher_cost_usd"],
            "student_handled_fraction": row["student_handled_fraction"],
            "reference_warmup_teacher_usd": row["warmup_teacher_api_cost_usd"],
            "reference_stream_teacher_usd_per_request": (
                row["always_teacher_cost_usd"] - row["warmup_teacher_api_cost_usd"]) / 4000,
            "warmup_teacher_usd": row["warmup_teacher_api_cost_usd"],
            "stream_teacher_usd_per_request": (
                row["teacher_api_cost_usd"] - row["warmup_teacher_api_cost_usd"]) / 4000,
            "warmup_student_cpu_seconds": row["warmup_student_compute_scenario_usd"] / cpu_usd_per_hour * 3600,
            "stream_student_cpu_seconds_per_request": (
                row["student_compute_scenario_usd"] - row["warmup_student_compute_scenario_usd"]) / cpu_usd_per_hour * 3600 / 4000,
        })
    return result


def _budget_methods(payload: dict, cpu_usd_per_hour: float) -> list[dict]:
    result = []
    if cpu_usd_per_hour <= 0:
        raise ValueError("budget campaign requires a positive CPU valuation")
    reference_accuracy = payload["teacher_stream_accuracy"]
    for key, policy in payload["policies"].items():
        runs = [row for row in payload["run_details"] if row["policy"] == key]
        if len(runs) != len(payload["seeds"]):
            raise ValueError("incomplete budget strategy")
        first = [r["cost_curve"][0] for r in runs]
        last = [r["cost_curve"][-1] for r in runs]
        warmup_teacher = mean(x["teacher_cost_cumulative_usd"] for x in first)
        teacher_total = mean(x["teacher_cost_cumulative_usd"] for x in last)
        warmup_compute = mean(x["student_compute_cumulative_usd"] for x in first)
        compute_total = mean(x["student_compute_cumulative_usd"] for x in last)
        reference = payload["always_teacher_cost_usd_mean"]
        result.append({
            "name": key, "source": "equal-budget campaign",
            "returned_accuracy": policy["metrics"]["returned_accuracy"]["mean"],
            "reference_accuracy": reference_accuracy,
            "observed_deployment_usd": policy["metrics"]["deployment_total_usd"]["mean"],
            "observed_reference_usd": reference,
            "student_handled_fraction": .8,
            "reference_warmup_teacher_usd": warmup_teacher,
            "reference_stream_teacher_usd_per_request": (reference - warmup_teacher) / 4000,
            "warmup_teacher_usd": warmup_teacher,
            "stream_teacher_usd_per_request": (teacher_total - warmup_teacher) / 4000,
            "warmup_student_cpu_seconds": warmup_compute / cpu_usd_per_hour * 3600,
            "stream_student_cpu_seconds_per_request": (compute_total - warmup_compute) / cpu_usd_per_hour * 3600 / 4000,
        })
    return result


def observed_error_tradeoff(method: dict, error_loss: float) -> dict:
    extra_errors = 4000 * (method["reference_accuracy"] - method["returned_accuracy"])
    savings = method["observed_reference_usd"] - method["observed_deployment_usd"]
    return {"assumed_loss_per_additional_error_usd": error_loss,
            "additional_errors_per_4000": extra_errors,
            "deployment_savings_usd": savings,
            "net_benefit_after_errors_usd": savings - extra_errors * error_loss,
            "zero_net_error_loss_usd": savings / extra_errors if extra_errors > 0 else None}


def plot(result: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = {row["name"]: row for row in result["methods"]}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for name in result["config"]["highlight_methods"]:
        row = methods[name]
        error = [observed_error_tradeoff(row, x) for x in result["config"]["error_loss_usd"]]
        axes[0].plot([x["assumed_loss_per_additional_error_usd"] for x in error],
                     [x["net_benefit_after_errors_usd"] for x in error], marker="o", label=name)
        future = [scenario_net(row, q, result["config"]["future_horizon_days"],
                               result["config"]["hardware_scenario"])
                  for q in result["config"]["future_daily_requests"]]
        axes[1].plot([x["daily_requests"] for x in future],
                     [x["net_benefit_usd"] for x in future], marker="o", label=name)
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set(xlabel="Assumed loss per extra classification error (USD)",
                ylabel="Observed net benefit per 4,000 scored requests (USD)")
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set(xlabel="Future requests per day (log scale)",
                ylabel="Modeled 30-day benefit after depreciation (USD)", xscale="log")
    axes[0].legend(); axes[1].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    fig.suptitle("Economic sensitivity: observed error cost and illustrative owned CPU")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/trec_economics.json"))
    parser.add_argument("--threshold-summary", type=Path, default=Path("report/threshold_sweep_summary.json"))
    parser.add_argument("--budget-summary", type=Path, default=Path("report/b_experiment_summary.json"))
    parser.add_argument("--budget-config", type=Path, default=Path("configs/trec_deepseek_b.json"))
    parser.add_argument("--summary", type=Path, default=Path("report/economics_summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("report/figures/economics_sensitivity.png"))
    args = parser.parse_args()
    config = load(args.config)
    if config["schema_version"] != 1 or config["future_horizon_days"] <= 0:
        raise ValueError("invalid economics config")
    threshold, budget = load(args.threshold_summary), load(args.budget_summary)
    budget_config = load(args.budget_config)
    if digest(args.budget_config) != budget["campaign_config_sha256"]:
        raise ValueError("budget campaign config SHA-256 differs from the report")
    if threshold["teacher_ledger_sha256"] != budget["teacher_ledger_sha256"]:
        raise ValueError("cost sources use different teacher ledgers")
    methods = _threshold_methods(threshold) + _budget_methods(budget, budget_config["compute_usd_per_hour"])
    if len({m["name"] for m in methods}) != len(methods):
        raise ValueError("duplicate method name")
    result = {"config": config, "source_sha256": {
        "threshold": digest(args.threshold_summary), "budget": digest(args.budget_summary)},
        "methods": methods,
        "observed_error_tradeoff": {m["name"]: [observed_error_tradeoff(m, x)
                                  for x in config["error_loss_usd"]] for m in methods},
        "future_hardware_scenarios": {m["name"]: [
            scenario_net(m, q, config["future_horizon_days"], config["hardware_scenario"])
            for q in config["future_daily_requests"]] for m in methods},
        "limitations": "Future cases assume stationary token mix, routing fraction, accuracy and measured CPU work; no capacity/SLA guarantee. Hardware figures are illustrative assumptions, not bills."}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(result, args.figure)


if __name__ == "__main__":
    main()
