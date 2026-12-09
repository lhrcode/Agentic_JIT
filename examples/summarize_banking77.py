"""Verify and summarize three-order, same-budget Banking77 DeepSeek replays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import f1_score

from examples.banking77_jit import config, read_jsonl
from src.teacher import AnnotationStore, ReplayTeacher
from src.teacher.__main__ import read_examples


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(gold, predicted, labels) -> dict:
    return {"accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/banking77"))
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/teacher/banking77-deepseek-v2"))
    parser.add_argument("--results", type=Path, default=Path("results/banking77"))
    parser.add_argument("--training-results", type=Path, default=Path("results/banking77-training"))
    parser.add_argument("--out", type=Path, default=Path("report/banking77_jit_summary.json"))
    args = parser.parse_args()
    labels = tuple(json.loads((args.dataset / "categories.json").read_text()))
    if len(labels) != 77:
        raise ValueError("incorrect label space")
    stream = read_examples(args.dataset / "stream.jsonl")
    truth = {row["id"]: row["label"] for row in
             read_jsonl(args.dataset / "scorer" / "stream.jsonl")}
    if len(stream) != 1540 or len(truth) != 1540:
        raise ValueError("incorrect stream size")
    teacher = ReplayTeacher(args.teacher, config(args.dataset))
    teacher_rows = teacher.query(stream)
    warm = read_examples(args.dataset / "warmup.jsonl")
    all_teacher_rows = teacher.query(warm + stream)
    teacher_score = score([truth[row.id] for row in teacher_rows],
                          [row.teacher_label for row in teacher_rows], labels)
    runs = []
    for encoder in ("minilm", "bge"):
        for seed in (7, 19, 41):
            for policy in ("confidence", "audit3", "random"):
                folder = args.results / f"s{seed}-{encoder}-{policy}"
                metrics = json.loads((folder / "metrics.json").read_text())
                manifest = json.loads((folder / "manifest.json").read_text())
                events = json.loads((folder / "events.json").read_text())["events"]
                online = [row for row in events if row["batch"] > 0]
                if (len(online) != 1540 or metrics["warmup_queries"] != 385 or
                        metrics["stream_queries"] != 300 or
                        {row["example_id"] for row in online} != set(truth) or
                        manifest["teacher_ledger_sha256"] != digest(args.teacher / "ledger.jsonl") or
                        manifest["policy"] != policy or manifest["encoder"] != encoder):
                    raise ValueError(f"invalid run: {folder}")
                gold = [truth[row["example_id"]] for row in online]
                student = score(gold, [row["prediction"] for row in online], labels)
                returned = score(gold, [row["returned_answer"] for row in online], labels)
                if (abs(student["accuracy"] - metrics["student_accuracy_before_feedback"]) > 1e-12 or
                        abs(returned["accuracy"] - metrics["returned_accuracy"]) > 1e-12):
                    raise ValueError("saved metrics disagree with event log")
                runs.append({"encoder": encoder, "seed": seed, "policy": policy,
                             "student_pre_feedback": student, "returned": returned,
                             "bypass_errors": metrics["bypass_errors"],
                             "student_ece": metrics["student_ece"],
                             "student_risk_at_coverage": {
                                 str(fraction): metrics["risk_coverage"][round(fraction * 1540) - 1]["risk"]
                                 for fraction in (0.2, 0.4, 0.6, 0.8, 1.0)},
                             "teacher_cost_including_warmup_usd": metrics["teacher_cost_including_warmup"],
                             "student_deployment_compute_seconds": metrics["student_deployment_compute_seconds"],
                             "event_sha256": digest(folder / "events.json")})
    means = {}
    for encoder in ("minilm", "bge"):
        for policy in ("confidence", "audit3", "random"):
            subset = [row for row in runs if row["encoder"] == encoder and row["policy"] == policy]
            means[f"{encoder}-{policy}"] = {
                scope: {key: {"mean": mean(row[scope][key] for row in subset),
                              "sd_across_orders": stdev(row[scope][key] for row in subset)}
                        for key in ("accuracy", "macro_f1")}
                for scope in ("student_pre_feedback", "returned")}
            means[f"{encoder}-{policy}"]["bypass_errors_mean"] = mean(
                row["bypass_errors"] for row in subset)
            means[f"{encoder}-{policy}"]["teacher_cost_including_warmup_usd_mean"] = mean(
                row["teacher_cost_including_warmup_usd"] for row in subset)
            means[f"{encoder}-{policy}"]["student_ece_mean"] = mean(
                row["student_ece"] for row in subset)
            means[f"{encoder}-{policy}"]["student_deployment_compute_seconds_mean"] = mean(
                row["student_deployment_compute_seconds"] for row in subset)
            means[f"{encoder}-{policy}"]["student_risk_at_coverage_mean"] = {
                str(fraction): mean(row["student_risk_at_coverage"][str(fraction)] for row in subset)
                for fraction in (0.2, 0.4, 0.6, 0.8, 1.0)}
    training_runs = []
    for seed in (7, 19, 41):
        for mode in ("all", "recent385", "auto"):
            folder = args.training_results / f"s{seed}-{mode}"
            metrics = json.loads((folder / "metrics.json").read_text())
            manifest = json.loads((folder / "manifest.json").read_text())
            events = json.loads((folder / "events.json").read_text())["events"]
            online = [row for row in events if row["batch"] > 0]
            if (len(online) != 1540 or {row["example_id"] for row in online} != set(truth) or
                    manifest["teacher_ledger_sha256"] != digest(args.teacher / "ledger.jsonl") or
                    metrics["teacher_calls_including_dev"] != (839 if mode == "auto" else 685)):
                raise ValueError(f"invalid training selection run: {folder}")
            returned = score([truth[row["example_id"]] for row in online],
                             [row["returned_answer"] for row in online], labels)
            trace = json.loads((folder / "selection.json").read_text())
            training_runs.append({"seed": seed, "mode": mode, "returned": returned,
                                  "student_accuracy": metrics["student_accuracy_before_feedback"],
                                  "teacher_calls_including_dev": metrics["teacher_calls_including_dev"],
                                  "selected_recent_count": sum(row["selected"] == "recent385" for row in trace)})
    training_summary = {
        mode: {"returned_accuracy_mean": mean(row["returned"]["accuracy"] for row in training_runs
                                                 if row["mode"] == mode),
               "returned_macro_f1_mean": mean(row["returned"]["macro_f1"] for row in training_runs
                                                 if row["mode"] == mode),
               "student_accuracy_mean": mean(row["student_accuracy"] for row in training_runs
                                               if row["mode"] == mode),
               "teacher_calls_including_dev": 839 if mode == "auto" else 685,
               "selected_recent_total": sum(row["selected_recent_count"] for row in training_runs
                                            if row["mode"] == mode)}
        for mode in ("all", "recent385", "auto")}
    ledger = read_jsonl(args.teacher / "ledger.jsonl")
    campaign = AnnotationStore(args.teacher).summary()
    output = {"scope": "exploratory 77-class online JIT, same 1540 items in three orders",
              "dataset_manifest": json.loads((args.dataset / "manifest.json").read_text()),
              "teacher_ledger_sha256": digest(args.teacher / "ledger.jsonl"),
              "teacher_on_stream": teacher_score,
              "always_teacher_warmup_and_stream_cost_usd": sum(row.cost for row in all_teacher_rows),
              "always_teacher_warmup_and_stream_calls": len(all_teacher_rows),
              "deployment_teacher_calls": 685,
              "full_offline_label_campaign_calls": 2079,
              "physical_annotation_campaign": {
                  "paid_request_attempts": campaign["paid_request_attempts"],
                  "successful_annotations": campaign["successful_annotations"],
                  "model_cost_estimate_usd": campaign["model_cost_estimate_usd"],
                  "unknown_billing_attempts": campaign["unknown_billing_attempts"],
                  "invalid_label_attempts": sum(row.get("outcome") == "invalid_label" for row in ledger),
                  "repair_requests": sum(row.get("request_kind") == "repair" for row in ledger),
                  "canonicalized_answers": sum(row.get("annotation", {}).get("normalization_applied", False)
                                               for row in ledger)},
              "runs": runs, "means": means,
              "training_selection_runs": training_runs,
              "training_selection_summary": training_summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"teacher": teacher_score, "means": means}, indent=2))


if __name__ == "__main__":
    main()
