"""Summarize paired, exploratory class-balanced JIT replays without rescoring them."""

import hashlib
import json
from pathlib import Path
from statistics import mean


SEEDS = (7, 19, 41)
BUDGETS = (20, 40, 60, 80)
ROOT = Path("results")
OUTPUT = Path("report/balanced_budget_summary.json")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(path: Path) -> dict:
    manifest, metrics = load(path / "manifest.json"), load(path / "metrics.json")
    return {
        "manifest_sha256": sha256(path / "manifest.json"),
        "metrics_sha256": sha256(path / "metrics.json"),
        "dataset_sha256": manifest["file_sha256"],
        "teacher_ledger_sha256": manifest["teacher_file_sha256"],
        "teacher_mode": manifest["teacher_mode"],
        "class_weight": manifest.get("student_class_weight", "none"),
        "config": manifest["config"],
        "student_accuracy": metrics["student_accuracy_before_feedback"],
        "returned_accuracy": metrics["returned_accuracy"],
        "student_accuracy_by_class": metrics["student_accuracy_by_class"],
        "bypass_errors": metrics["bypass_errors"],
        "warmup_queries": metrics["warmup_queries"],
        "stream_queries": metrics["stream_queries"],
        "deployment_cost_usd": metrics["deployment_total_usd"],
        "physical_teacher_api_usd_this_replay": metrics["physical_teacher_api_usd_this_replay"],
    }


def main() -> None:
    original = {seed: summarize(ROOT / "b-campaign" / f"s{seed}-confidence-a0") for seed in SEEDS}
    runs = {}
    for budget in BUDGETS:
        rows = []
        for seed in SEEDS:
            path = ROOT / (f"balanced-s{seed}" if budget == 40 else
                           f"balanced-b{budget}-s{seed}")
            row = summarize(path)
            base = original[seed]
            if (row["teacher_mode"] != "deepseek-replay" or row["class_weight"] != "balanced" or
                    row["config"]["seed"] != seed or row["config"]["query_budget"] != budget or
                    row["config"]["warmup_size"] != 200 or row["config"]["batch_size"] != 200 or
                    row["warmup_queries"] != 200 or row["stream_queries"] != 20 * budget or
                    row["physical_teacher_api_usd_this_replay"] != 0 or
                    row["dataset_sha256"] != base["dataset_sha256"] or
                    row["teacher_ledger_sha256"] != base["teacher_ledger_sha256"]):
                raise ValueError(f"unpaired or incorrectly configured replay: {path}")
            rows.append({"seed": seed, **row})
        runs[str(budget)] = {
            "per_seed": rows,
            "mean": {
                "student_accuracy": mean(row["student_accuracy"] for row in rows),
                "returned_accuracy": mean(row["returned_accuracy"] for row in rows),
                "bypass_errors": mean(row["bypass_errors"] for row in rows),
                "deployment_cost_usd": mean(row["deployment_cost_usd"] for row in rows),
                "student_accuracy_by_class": {
                    label: mean(row["student_accuracy_by_class"][label] for row in rows)
                    for label in rows[0]["student_accuracy_by_class"]},
            },
        }
    for seed, row in original.items():
        if (row["teacher_mode"] != "deepseek-replay" or row["class_weight"] != "none" or
                row["config"]["seed"] != seed or row["config"]["query_budget"] != 40 or
                row["warmup_queries"] != 200 or row["stream_queries"] != 800):
            raise ValueError(f"unexpected original replay: seed {seed}")
    auto = []
    for seed in SEEDS:
        path = ROOT / f"auto-s{seed}"
        row = summarize(path)
        metrics = load(path / "metrics.json")
        trace = load(path / "auto_selection.json")
        base = original[seed]
        if (row["teacher_mode"] != "deepseek-replay" or row["class_weight"] != "auto" or
                row["config"]["seed"] != seed or row["config"]["query_budget"] != 40 or
                row["warmup_queries"] != 200 or row["stream_queries"] != 800 or
                row["dataset_sha256"] != base["dataset_sha256"] or
                row["teacher_ledger_sha256"] != base["teacher_ledger_sha256"] or
                metrics["selection_validation_teacher_calls"] != 72 or
                metrics["physical_teacher_api_usd_this_replay"] != 0 or
                len(trace) != 21 or
                [event["training_labels"] for event in trace] != list(range(200, 1001, 40))):
            raise ValueError(f"invalid automatic student replay: {path}")
        auto.append({"seed": seed, **row,
                     "validation_teacher_calls": metrics["selection_validation_teacher_calls"],
                     "validation_teacher_cost_usd": metrics["selection_validation_teacher_usd"],
                     "deployment_cost_including_validation_usd": metrics["deployment_total_usd_including_validation"],
                     "selection_trace_sha256": sha256(path / "auto_selection.json"),
                     "selection_counts": {name: sum(event["selected"] == name for event in trace)
                                          for name in ("plain", "balanced")}})
    auto_bge = []
    for seed in SEEDS:
        path = ROOT / f"auto-bge-s{seed}"
        row = summarize(path)
        manifest = load(path / "manifest.json")
        metrics = load(path / "metrics.json")
        trace = load(path / "auto_selection.json")
        base = original[seed]
        if (row["teacher_mode"] != "deepseek-replay" or row["class_weight"] != "auto" or
                not manifest["auto_bge"] or set(manifest["candidate_encoder_fingerprints"]) !=
                {"plain", "balanced", "bge"} or
                row["config"]["seed"] != seed or row["config"]["query_budget"] != 40 or
                row["warmup_queries"] != 200 or row["stream_queries"] != 800 or
                row["dataset_sha256"] != base["dataset_sha256"] or
                row["teacher_ledger_sha256"] != base["teacher_ledger_sha256"] or
                metrics["selection_validation_teacher_calls"] != 72 or
                metrics["physical_teacher_api_usd_this_replay"] != 0 or
                len(trace) != 21 or
                [event["training_labels"] for event in trace] != list(range(200, 1001, 40)) or
                any({candidate["name"] for candidate in event["candidates"]} !=
                    {"plain", "balanced", "bge"} for event in trace)):
            raise ValueError(f"invalid automatic BGE student replay: {path}")
        auto_bge.append({"seed": seed, **row,
                         "validation_teacher_calls": metrics["selection_validation_teacher_calls"],
                         "validation_teacher_cost_usd": metrics["selection_validation_teacher_usd"],
                         "deployment_cost_including_validation_usd": metrics["deployment_total_usd_including_validation"],
                         "selection_trace_sha256": sha256(path / "auto_selection.json"),
                         "selection_counts": {name: sum(event["selected"] == name for event in trace)
                                              for name in ("plain", "balanced", "bge")}})
    payload = {
        "schema_version": 1,
        "scope": "exploratory online replay on the existing 4000-request TREC stream",
        "seeds": SEEDS,
        "original_budget40": {
            "per_seed": [{"seed": seed, **row} for seed, row in original.items()],
            "mean": {
                "student_accuracy": mean(row["student_accuracy"] for row in original.values()),
                "returned_accuracy": mean(row["returned_accuracy"] for row in original.values()),
                "bypass_errors": mean(row["bypass_errors"] for row in original.values()),
                "deployment_cost_usd": mean(row["deployment_cost_usd"] for row in original.values()),
            },
        },
        "balanced_budgets": runs,
        "automatic_budget40": {
            "per_seed": auto,
            "mean": {
                "student_accuracy": mean(row["student_accuracy"] for row in auto),
                "returned_accuracy": mean(row["returned_accuracy"] for row in auto),
                "bypass_errors": mean(row["bypass_errors"] for row in auto),
                "deployment_cost_usd": mean(row["deployment_cost_usd"] for row in auto),
                "deployment_cost_including_validation_usd": mean(
                    row["deployment_cost_including_validation_usd"] for row in auto),
                "validation_teacher_cost_usd": mean(row["validation_teacher_cost_usd"] for row in auto),
            },
        },
        "automatic_bge_budget40": {
            "per_seed": auto_bge,
            "mean": {
                "student_accuracy": mean(row["student_accuracy"] for row in auto_bge),
                "returned_accuracy": mean(row["returned_accuracy"] for row in auto_bge),
                "bypass_errors": mean(row["bypass_errors"] for row in auto_bge),
                "deployment_cost_usd": mean(row["deployment_cost_usd"] for row in auto_bge),
                "deployment_cost_including_validation_usd": mean(
                    row["deployment_cost_including_validation_usd"] for row in auto_bge),
            },
        },
        "note": "Scorer truth is used only by the existing post-run evaluator. These variants were explored after the frozen B campaign and must not be reported as preregistered results.",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
