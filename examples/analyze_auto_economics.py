"""Reprice automatic JIT routes against teacher API cost and owned hardware."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from examples.analyze_economics import hardware_daily_usd, scenario_net


SEEDS = (7, 19, 41)
VARIANTS = {"fixed_cap40": "auto-bge-s{seed}",
            "threshold_095_cap40": "auto-bge-cap0.95-s{seed}",
            "threshold_035_cap40": "auto-bge-cap0.35-s{seed}"}
OUT = Path("report/auto_routing_economics.json")
FIGURE = Path("report/figures/auto_routing_economics.png")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_seconds(rows: list[dict]) -> float:
    return sum(row["deployment_compute_ms"] + row["deployment_overhead_ms"] +
               row["deployment_setup_ms"] for row in rows) / 1000


def break_even_daily(method: dict, days: int, scenario: dict, error_loss: float = 0.0) -> int | None:
    zero = scenario_net(method, 0, days, scenario, error_loss)["net_benefit_usd"]
    one = scenario_net(method, 1, days, scenario, error_loss)["net_benefit_usd"]
    gain = one - zero
    if zero > 0:
        return 0
    if gain <= 0:
        return None
    return math.floor(-zero / gain) + 1


def plot(payload: dict, config: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)
    palette = {"fixed_cap40": "#225ea8", "threshold_095_cap40": "#41ab5d",
               "threshold_035_cap40": "#cc4c02"}
    labels = {"fixed_cap40": "Auto, cap 40", "threshold_035_cap40": "Auto, threshold 0.35 + cap 40"}
    for name in ("fixed_cap40", "threshold_035_cap40"):
        curves = [row["batch_cost_curve_cpu_proxy"] for row in payload["methods"][name]["per_seed"]]
        axes[0].plot([x["requests"] for x in curves[0]],
                     [mean(curve[index]["method_usd"] for curve in curves)
                      for index in range(len(curves[0]))], marker="o", ms=2.5,
                     label=labels[name], color=palette[name])
    reference = payload["methods"]["fixed_cap40"]["per_seed"]
    axes[0].plot([x["requests"] for x in reference[0]["batch_cost_curve_cpu_proxy"]],
                 [mean(row["batch_cost_curve_cpu_proxy"][index]["always_teacher_usd"]
                       for row in reference) for index in range(21)],
                 color="black", linestyle="--", label="always DeepSeek")
    axes[0].set(xlabel="Requests including 200 warmup", ylabel="Cumulative USD, CPU proxy",
                title="Observed replay cost; 72 development labels included")
    for name in ("fixed_cap40", "threshold_035_cap40"):
        data = payload["methods"][name]
        for error_loss, linestyle in (("0.0", "-"), ("0.0005", ":")):
            daily = config["future_daily_requests"]
            axes[1].plot(daily, [scenario_net(data["scenario_model"], q,
                                             payload["horizon_days"], payload["hardware_scenario"],
                                             float(error_loss))["net_benefit_usd"] for q in daily],
                color=palette[name], linestyle=linestyle,
                label=f"{labels[name]}, error loss ${error_loss}")
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set(xlabel="Requests per day", ylabel="Modeled 30-day net benefit (USD)",
                xscale="log", title="API savings after depreciation and power")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=180)
    plt.close(fig)


def main():
    economics_config = load(Path("configs/trec_economics.json"))
    scenario = economics_config["hardware_scenario"]
    days = economics_config["future_horizon_days"]
    reference = load(Path("report/b_experiment_summary.json"))
    reference_cost = reference["always_teacher_cost_usd_mean"]
    reference_accuracy = reference["teacher_stream_accuracy"]
    rows = {}
    for variant, pattern in VARIANTS.items():
        samples = []
        for seed in SEEDS:
            path = Path("results") / pattern.format(seed=seed)
            metrics = load(path / "metrics.json")
            events = load(path / "events.json")["events"]
            usage = load(path / "usage.json")
            manifest = load(path / "manifest.json")
            warmup = [row for row in events if row["batch"] == 0]
            scored = [row for row in events if row["batch"] > 0]
            expected_policy = "confidence" if variant == "fixed_cap40" else "threshold_cap"
            expected_threshold = (None if variant == "fixed_cap40" else
                                  0.95 if variant == "threshold_095_cap40" else 0.35)
            original = load(Path(f"results/b-campaign/s{seed}-confidence-a0/manifest.json"))
            if (manifest["policy"] != expected_policy or
                    manifest.get("confidence_threshold") != expected_threshold or
                    manifest["student_class_weight"] != "auto" or not manifest["auto_bge"] or
                    manifest["config"]["seed"] != seed or
                    manifest["config"]["query_budget"] != 40 or
                    manifest["file_sha256"] != original["file_sha256"] or
                    manifest["teacher_file_sha256"] != original["teacher_file_sha256"] or
                    metrics["selection_validation_teacher_calls"] != 72 or
                    len(warmup) != 200 or len(scored) != 4000 or
                    len(usage) != 12 + 20 * 14):
                raise ValueError(f"auto route source mismatch: {path}")
            warmup_teacher = sum(row["teacher_cost"] for row in warmup)
            stream_teacher = sum(row["teacher_cost"] for row in scored)
            validation_teacher = metrics["selection_validation_teacher_usd"]
            warmup_cpu = cpu_seconds(usage[:12])
            stream_cpu = cpu_seconds(usage[12:])
            if (not math.isclose(warmup_teacher + stream_teacher,
                                 metrics["teacher_cost_including_warmup"], abs_tol=1e-9) or
                    not math.isclose((warmup_cpu + stream_cpu) * .1 / 3600,
                                     metrics["student_component_deployment_cost_usd"], abs_tol=1e-9)):
                raise ValueError(f"unreconciled API or CPU cost: {path}")
            reference_run = next(row for row in reference["run_details"]
                                 if row["seed"] == seed and row["policy"] == "confidence-a0")
            curve = []
            for batch in range(21):
                step = reference_run["cost_curve"][batch]
                projected = (validation_teacher +
                             sum(row["teacher_cost"] for row in events if row["batch"] <= batch) +
                             cpu_seconds(usage[:12 + 14 * batch]) * .1 / 3600)
                if step["requests"] != 200 + 200 * batch:
                    raise ValueError("reference cost curve has a different request horizon")
                curve.append({"requests": step["requests"], "method_usd": projected,
                              "always_teacher_usd": step["always_teacher_cost_usd"]})
            if not math.isclose(curve[-1]["method_usd"],
                                metrics["deployment_total_usd_including_validation"], abs_tol=1e-9):
                raise ValueError("cumulative auto route does not match deployment metric")
            cheaper = [row["method_usd"] < row["always_teacher_usd"] for row in curve]
            first_cheaper = next((row["requests"] for row, yes in zip(curve, cheaper) if yes), None)
            sustained_cheaper = next((curve[index]["requests"] for index in range(len(curve))
                                      if all(cheaper[index:])), None)
            samples.append({"seed": seed, "stream_teacher_calls": metrics["stream_queries"],
                            "student_accuracy": metrics["student_accuracy_before_feedback"],
                            "returned_accuracy": metrics["returned_accuracy"],
                            "warmup_teacher_usd": warmup_teacher,
                            "stream_teacher_usd": stream_teacher,
                            "validation_teacher_usd": validation_teacher,
                            "warmup_cpu_seconds": warmup_cpu,
                            "stream_cpu_seconds": stream_cpu,
                            "observed_deployment_usd_including_validation": metrics[
                                "deployment_total_usd_including_validation"],
                            "batch_cost_curve_cpu_proxy": curve,
                            "first_cheaper_request_cpu_proxy": first_cheaper,
                            "sustained_cheaper_request_cpu_proxy": sustained_cheaper,
                            "manifest_sha256": digest(path / "manifest.json"),
                            "metrics_sha256": digest(path / "metrics.json"),
                            "usage_sha256": digest(path / "usage.json")})
        average = {key: mean(row[key] for row in samples) for key in (
            "stream_teacher_calls", "student_accuracy", "returned_accuracy",
            "warmup_teacher_usd", "stream_teacher_usd", "validation_teacher_usd",
            "warmup_cpu_seconds", "stream_cpu_seconds",
            "observed_deployment_usd_including_validation")}
        warmup_reference = average["warmup_teacher_usd"]
        method = {
            "returned_accuracy": average["returned_accuracy"],
            "reference_accuracy": reference_accuracy,
            "reference_warmup_teacher_usd": warmup_reference,
            "reference_stream_teacher_usd_per_request": (reference_cost - warmup_reference) / 4000,
            "warmup_teacher_usd": average["warmup_teacher_usd"] + average["validation_teacher_usd"],
            "stream_teacher_usd_per_request": average["stream_teacher_usd"] / 4000,
            "warmup_student_cpu_seconds": average["warmup_cpu_seconds"],
            "stream_student_cpu_seconds_per_request": average["stream_cpu_seconds"] / 4000,
        }
        scenarios = {str(rate): {
            "break_even_daily_requests": break_even_daily(method, days, scenario, rate),
            "at_1000_per_day": scenario_net(method, 1000, days, scenario, rate),
            "at_10000_per_day": scenario_net(method, 10000, days, scenario, rate),
        } for rate in (0.0, 0.0005, 0.001)}
        rows[variant] = {"per_seed": samples, "mean": average,
                         "scenario_model": method,
                         "student_handled_fraction": 1 - average["stream_teacher_calls"] / 4000,
                         "teacher_api_savings_observed_usd": reference_cost -
                         average["warmup_teacher_usd"] - average["stream_teacher_usd"] -
                         average["validation_teacher_usd"],
                         "error_loss_break_even_observed_usd": (
                             (reference_cost - average["observed_deployment_usd_including_validation"]) /
                             (4000 * (reference_accuracy - average["returned_accuracy"]))),
                         "modeled_hardware_scenarios": scenarios}
    payload = {"schema_version": 1, "reference": "always DeepSeek on the same 200 warmup and 4000 scored requests",
               "reference_api_usd": reference_cost, "reference_accuracy": reference_accuracy,
               "source_sha256": {"baseline_summary": digest(Path("report/b_experiment_summary.json")),
                                 "economics_config": digest(Path("configs/trec_economics.json"))},
               "hardware_scenario": scenario, "horizon_days": days,
               "allocated_depreciation_30_days_usd": hardware_daily_usd(scenario) * days,
               "methods": rows,
               "caveat": "Illustrative owned CPU, not actual Mac depreciation. Future request mix, routing, quality and training compute are linearly extrapolated from 4000 observed TREC requests; no capacity or latency guarantee. The CPU $0.10/hour proxy is removed before adding depreciation and power."}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    plot(payload, economics_config)


if __name__ == "__main__":
    main()
