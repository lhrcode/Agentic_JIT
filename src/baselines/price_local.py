"""Price recorded local baselines under explicit CPU/GPU hourly scenarios.

No model is loaded and no new labels are acquired. These are counterfactual
resource valuations, not API invoices or measured electricity bills.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .core import BaselineRun, break_even


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return float(value)


def price_runs(payloads: Sequence[Mapping[str, Any]], qwen_manifest: Mapping[str, Any], *,
               cpu_per_hour: float, gpu_per_hour: float,
               qwen_load_ms: float | None = None) -> dict[str, Any]:
    cpu_per_hour = _number(cpu_per_hour, "CPU hourly price")
    gpu_per_hour = _number(gpu_per_hour, "GPU hourly price")
    load_ms = qwen_manifest.get("load_ms") if qwen_load_ms is None else qwen_load_ms
    load_ms = _number(load_ms, "Qwen manifest load_ms (or explicit --qwen-load-ms override)")
    if qwen_manifest.get("api_usd", 0) != 0:
        raise ValueError("this tool prices local Qwen inference, not paid API annotations")
    if not str(qwen_manifest.get("device", "")).startswith("cuda"):
        raise ValueError("this scenario expects recorded Qwen GPU inference")
    runs: list[BaselineRun] = []
    summaries: list[dict[str, Any]] = []
    known_methods: set[str] = set()
    input_hashes: dict[str, str] = {}
    horizon = None
    cpu_operations = {"embedding", "student_train", "student_predict", "student_fit",
                      "exact_cache_lookup", "exact_cache_insert", "semantic_cache_lookup", "semantic_cache_insert"}

    for payload in payloads:
        for name in ("warmup", "stream", "truth"):
            digest = payload.get("input_files", {}).get(name, {}).get("sha256")
            if digest is not None:
                if name in input_hashes and input_hashes[name] != digest:
                    raise ValueError(f"inconsistent {name} input SHA across baseline artifacts")
                input_hashes[name] = digest
        summary_map = {row["method"]: row for row in payload.get("summaries", [])}
        for original in payload["runs"]:
            method = original["method"]
            if method in known_methods:
                raise ValueError(f"duplicate method {method}")
            known_methods.add(method)
            events = copy.deepcopy(original["events"])
            current_horizon = [(event["id"], event["phase"]) for event in events]
            if horizon is None:
                horizon = current_horizon
            elif horizon != current_horizon:
                raise ValueError("all priced methods need identical ordered IDs and warm-up boundary")
            if any(event.get("request_number") != i + 1 for i, event in enumerate(events)):
                raise ValueError("request numbers must be contiguous and one-based")
            charges: list[dict[str, Any]] = []
            teacher_rows = [row for row in original["usage"] if row["operation"] == "teacher"]
            if original.get("metadata", {}).get("encoder_device", "cpu") != "cpu":
                raise ValueError("this scenario expects CPU embeddings/classifier components")
            if teacher_rows:
                expected_hash = qwen_manifest.get("output_sha256")
                recorded_hash = payload.get("input_files", {}).get("teacher_records", {}).get("sha256")
                if not expected_hash or recorded_hash != expected_hash:
                    raise ValueError("teacher annotation SHA must match the Qwen manifest")
                first = min(teacher_rows, key=lambda row: row["after_request"])
                charges.append({"operation": "qwen_load", "resource": "gpu", "elapsed_ms": load_ms,
                                "phase": first["phase"], "after_request": first["after_request"]})

            for row in original["usage"]:
                op = row["operation"]
                if not row.get("chargeable", True) or op.endswith("_inclusive_wall"):
                    continue
                number = row["after_request"]
                if type(number) is not int or not 1 <= number <= len(events):
                    raise ValueError("usage references an invalid request number")
                if events[number - 1]["phase"] != row["phase"]:
                    raise ValueError("usage phase differs from its request phase")
                if op == "teacher":
                    duration = _number(row.get("recorded_teacher_latency_ms"), "recorded teacher latency")
                    resource = "gpu"
                elif op in {"decider_load", "decider_predict"}:
                    if not str(original.get("metadata", {}).get("decider", {}).get("device", "")).startswith("cuda"):
                        raise ValueError("this scenario expects recorded Decider GPU inference")
                    duration = _number(row.get("wall_ms"), f"{op} wall_ms")
                    resource = "gpu"
                elif op in cpu_operations:
                    duration = _number(row.get("deployment_compute_ms"), f"{op} deployment_compute_ms")
                    # New records retain cold deployment setup and cache overhead.
                    # Refuse old embedding logs that cannot account for these.
                    if op == "embedding" and not {"deployment_setup_ms", "deployment_overhead_ms"} <= row.keys():
                        raise ValueError("old embedding accounting schema; rerun baselines with current usage records")
                    duration += _number(row.get("deployment_setup_ms", 0), f"{op} deployment_setup_ms")
                    duration += _number(row.get("deployment_overhead_ms", row.get("overhead_ms", 0)), f"{op} deployment_overhead_ms")
                    resource = "cpu"
                else:
                    raise ValueError(f"unrecognized priced operation {op!r}; refusing to silently omit it")
                charges.append({"operation": op, "resource": resource, "elapsed_ms": duration,
                                "phase": row["phase"], "after_request": number})
            if method == "decider" and sum(row["operation"] == "decider_load" for row in charges) != 1:
                raise ValueError("Decider pricing requires exactly one recorded model load")

            by_request = [0.0] * len(events)
            by_phase = {"warmup": 0.0, "stream": 0.0}
            resource_ms = {"cpu": 0.0, "gpu": 0.0}
            for charge in charges:
                rate = cpu_per_hour if charge["resource"] == "cpu" else gpu_per_hour
                charge["deployment_cost"] = charge["elapsed_ms"] * rate / 3_600_000
                resource_ms[charge["resource"]] += charge["elapsed_ms"]
                by_request[charge["after_request"] - 1] += charge["deployment_cost"]
                by_phase[charge["phase"]] += charge["deployment_cost"]
            running = 0.0
            for event, cost in zip(events, by_request):
                running += cost
                event["unpriced_cumulative_deployment_cost"] = event["cumulative_deployment_cost"]
                event["cumulative_deployment_cost"] = running
            metadata = copy.deepcopy(original.get("metadata", {}))
            metadata["scenario_pricing_only"] = True
            run = BaselineRun(method, events, charges, metadata)
            runs.append(run)
            summary = copy.deepcopy(summary_map.get(method, {"method": method}))
            summary["original_deployment_cost"] = summary.get("deployment_cost")
            if "physical_local_compute_cost" in summary:
                summary["original_physical_local_compute_cost"] = summary.pop("physical_local_compute_cost")
            summary.update(deployment_cost=sum(by_phase.values()), cost_by_phase=by_phase,
                           priced_resource_ms=resource_ms, scenario_pricing_only=True)
            summaries.append(summary)

    reference = next((run for run in runs if run.method == "always_teacher"), None)
    if reference is None:
        raise ValueError("include always_teacher for the always-Qwen reference")
    for run, summary in zip(runs, summaries):
        summary["break_even"] = break_even(run, reference)
    return {
        "schema_version": 1, "scenario_pricing_only": True,
        "input_sha256": input_hashes,
        "scenario": {"cpu_usd_per_hour": cpu_per_hour, "gpu_usd_per_hour": gpu_per_hour,
                     "qwen_load_ms": load_ms, "qwen_load_override": qwen_load_ms is not None,
                     "teacher_model": qwen_manifest.get("model"), "teacher_revision": qwen_manifest.get("revision"),
                     "time_basis": "recorded component elapsed time valued as reserved resource time; no new inference",
                     "limitations": "not actual cash spend; excludes idle capacity, power bills, download time and Python/report startup"},
        "summaries": summaries, "runs": [run.to_dict() for run in runs],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="baseline and Decider results JSON files")
    parser.add_argument("--qwen-manifest", required=True)
    parser.add_argument("--cpu-per-hour", type=float, required=True)
    parser.add_argument("--gpu-per-hour", type=float, required=True)
    parser.add_argument("--qwen-load-ms", type=float, help="explicit measured override for an older manifest")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    sources = [Path(path) for path in args.runs]
    manifest_path = Path(args.qwen_manifest)
    result = price_runs([json.loads(path.read_text(encoding="utf-8")) for path in sources],
                        json.loads(manifest_path.read_text(encoding="utf-8")),
                        cpu_per_hour=args.cpu_per_hour, gpu_per_hour=args.gpu_per_hour,
                        qwen_load_ms=args.qwen_load_ms)
    result["source_files"] = [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                              for path in [*sources, manifest_path]]
    output = Path(args.output)
    if output.resolve() in {path.resolve() for path in [*sources, manifest_path]}:
        parser.error("scenario output must not overwrite an input artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "scenario": result["scenario"], "summaries": result["summaries"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
