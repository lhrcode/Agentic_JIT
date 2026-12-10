"""Score saved TREC Gemma students on text-disjoint unused questions.

The final students come from the three conserved-budget audit-4 online replays.
Teacher answers were collected separately on this holdout. No holdout label is
used for training, model choice, or threshold tuning. The 20%-fallback score is
an offline fixed-student routing simulation, not another online training run.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.trec import LABELS
from src.teacher import AnnotationStore
from src.teacher.deepseek import TeacherConfig


SEEDS = (7, 19, 41)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def predict_gemma(model_path: Path, adapter: Path, texts: list[str]) -> tuple[list[str], list[float]]:
    # The base classification head is newly constructed on load; the trained
    # head must be present in the adapter rather than left at random weights.
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        if not any(key.endswith("score.weight") for key in weights.keys()):
            raise ValueError("saved LoRA adapter lacks its trained classification head")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                               trust_remote_code=False)
    tokenizer.padding_side = "right"
    base = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=len(LABELS), dtype=torch.float32,
        local_files_only=True, trust_remote_code=False,
        attn_implementation="eager")
    base.config.id2label = dict(enumerate(LABELS))
    base.config.label2id = {label: i for i, label in enumerate(LABELS)}
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False,
                                     local_files_only=True).to("mps")
    model.eval()
    labels, confidence = [], []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = tokenizer(texts[start:start + 16], padding=True,
                              truncation=True, max_length=64,
                              return_tensors="pt").to("mps")
            probabilities = torch.softmax(model(**batch).logits, dim=-1)
            values, indexes = probabilities.max(dim=-1)
            labels.extend(LABELS[int(i)] for i in indexes.cpu().tolist())
            confidence.extend(float(c) for c in values.cpu().tolist())
    del model, base, tokenizer
    gc.collect()
    torch.mps.empty_cache()
    return labels, confidence


def routed_labels(student: list[str], confidence: list[float], teacher: list[str]) -> tuple[list[str], list[int]]:
    routed = student.copy()
    selected_all = []
    for start in range(0, len(student), 200):
        end = min(start + 200, len(student))
        quota = round(0.2 * (end - start))
        selected = sorted(range(start, end), key=lambda i: (confidence[i], i))[:quota]
        for i in selected:
            routed[i] = teacher[i]
        selected_all.extend(selected)
    return routed, selected_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, holdout, model_path = args.repo.resolve(), args.holdout.resolve(), args.model_path.resolve()
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required for the saved Gemma adapters")
    inputs = read_jsonl(holdout / "inputs_unattempted.jsonl")
    truth_by_id = {row["id"]: row["label"] for row in read_jsonl(holdout / "truth_unattempted.jsonl")}
    if len(inputs) != 940 or set(truth_by_id) != {row["id"] for row in inputs}:
        raise ValueError("holdout cardinality or truth IDs changed")
    annotation_store = AnnotationStore(holdout / "teacher_unattempted")
    config = TeacherConfig()
    teacher_annotations = [annotation_store.annotations[config.key(row["text"]) ]
                           for row in inputs]
    teacher = [item["label"] for item in teacher_annotations]
    truth = [truth_by_id[row["id"]] for row in inputs]
    teacher_correct = np.array([int(a == b) for a, b in zip(teacher, truth)], dtype=np.int8)
    texts = [row["text"] for row in inputs]
    per_seed, student_arrays, returned_arrays = [], [], []
    source_hashes = {"holdout_inputs": digest(holdout / "inputs_unattempted.jsonl"),
                     "holdout_truth": digest(holdout / "truth_unattempted.jsonl"),
                     "holdout_teacher_ledger": digest(holdout / "teacher_unattempted/ledger.jsonl")}
    for seed in SEEDS:
        run = repo / "results/trec-gemma-conserved" / f"s{seed}"
        adapter = run / "final_adapter"
        saved_events = json.loads((run / "events.json").read_text())
        labeled = [row for row in saved_events["events"] if row["teacher_label"] is not None]
        if len(labeled) != 1000 or len({row["example_id"] for row in labeled}) != 1000:
            raise ValueError(f"unexpected seed-{seed} training labels")
        student, confidence = predict_gemma(model_path, adapter, texts)
        returned, selected = routed_labels(student, confidence, teacher)
        if len(selected) != 188:
            raise ValueError("unexpected simulated 20% teacher quota")
        student_correct = np.array([int(a == b) for a, b in zip(student, truth)], dtype=np.int8)
        returned_correct = np.array([int(a == b) for a, b in zip(returned, truth)], dtype=np.int8)
        student_arrays.append(student_correct)
        returned_arrays.append(returned_correct)
        errors_fixed = sum(student[i] != truth[i] and teacher[i] == truth[i]
                           for i in selected)
        new_errors = sum(student[i] == truth[i] and teacher[i] != truth[i]
                         for i in selected)
        per_seed.append({"seed": seed, "trained_teacher_labels": len(labeled),
                         "student_accuracy": float(student_correct.mean()),
                         "returned_accuracy": float(returned_correct.mean()),
                         "simulated_teacher_queries": len(selected),
                         "student_answers": len(inputs) - len(selected),
                         "mean_raw_confidence": float(np.mean(confidence)),
                         "errors_fixed_by_routing": errors_fixed,
                         "new_errors_from_routing": new_errors,
                         "teacher_accuracy_on_queried": mean(teacher[i] == truth[i]
                                                             for i in selected),
                         "simulated_selected_teacher_fee_usd": sum(
                             teacher_annotations[i]["cost_estimate_usd"] for i in selected)})
        source_hashes[f"seed_{seed}_events"] = digest(run / "events.json")
        source_hashes[f"seed_{seed}_adapter"] = digest(adapter / "adapter_model.safetensors")
        print(json.dumps(per_seed[-1]), flush=True)
    rng = np.random.default_rng(20261208)
    differences = {
        "student_minus_teacher": np.stack(student_arrays).mean(axis=0) - teacher_correct,
        "returned_minus_teacher": np.stack(returned_arrays).mean(axis=0) - teacher_correct,
    }
    intervals = {}
    for name, per_id in differences.items():
        draws = np.empty(20000)
        for start in range(0, len(draws), 250):
            end = min(start + 250, len(draws))
            indexes = rng.integers(0, len(inputs), size=(end - start, len(inputs)))
            draws[start:end] = per_id[indexes].mean(axis=1) * 100
        intervals[name] = {"delta_percentage_points": float(per_id.mean() * 100),
                           "paired_question_bootstrap_95_interval_pp":
                           [float(x) for x in np.percentile(draws, (2.5, 97.5))]}
    report = {
        "scope": "post-stream fixed final students on unused, text-disjoint original TREC train rows",
        "holdout_rows": len(inputs), "teacher_api_attempts_for_this_subsample":
        annotation_store.summary()["paid_request_attempts"],
        "teacher_api_fee_estimate_usd": annotation_store.summary()["model_cost_estimate_usd"],
        "excluded_rows_with_unknown_billing_from_sandbox_run": 12,
        "teacher_accuracy": float(teacher_correct.mean()),
        "per_seed": per_seed,
        "mean_sd_over_orders": {
            metric: {"mean": mean(row[metric] for row in per_seed),
                     "sample_sd": stdev(row[metric] for row in per_seed)}
            for metric in ("student_accuracy", "returned_accuracy")},
        "paired_bootstrap": {"questions": len(inputs), "resamples": 20000,
                             "seed": 20261208, "comparisons": intervals},
        "teacher_query_policy": "fixed 20% lowest raw confidence in each consecutive 200-row block; final 140-row block has 28 queries; no holdout retraining",
        "model_config_sha256": digest(model_path / "config.json"),
        "tokenizer_sha256": digest(model_path / "tokenizer.json"),
        "source_sha256": source_hashes,
        "limitations": ["The 952 unused rows share the original TREC source with the online stream, though normalized question texts are disjoint.",
                        "The saved adapters came from exploratory conserved-budget audit-4 runs, not the primary fixed-quota Gemma run.",
                        "This is a fixed post-stream student check and an offline routing simulation, not a fresh online training campaign.",
                        "The DeepSeek alias does not explicitly pin backend weights; the new campaign records a single fingerprint.",
                        "All teacher annotations were physically purchased for evaluation; 188 is the simulated service-query count per saved student."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"teacher_accuracy": report["teacher_accuracy"],
                      "mean_sd": report["mean_sd_over_orders"],
                      "paired_bootstrap": report["paired_bootstrap"]}, indent=2))


if __name__ == "__main__":
    main()
