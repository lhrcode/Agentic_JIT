"""Causal TREC replay selecting Gemma LoRA or frozen-embedding LR per batch.

All candidates train on the same released teacher labels. Selection uses only
72 independent DeepSeek-labeled development questions; scorer truth is loaded
after the complete replay. The frozen teacher ledger is used without API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from examples.run_gemma_online import GemmaOnlineStudent
from src.data.trec import LABELS, read_inputs
from src.evaluation.metrics import evaluate
from src.policies.audit import ConfidencePolicy, MixedAuditPolicy
from src.runner import BatchConfig, run_experiment
from src.student import BGEEncoder, CachedEncoder, MiniLMEncoder, ValidationSelectedStudent
from src.teacher import ReplayTeacher, TeacherError


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _macro_f1(expected: list[str], predicted: list[str]) -> float:
    scores = []
    for label in sorted(set(expected) | set(predicted)):
        tp = sum(y == label and p == label for y, p in zip(expected, predicted))
        fp = sum(y != label and p == label for y, p in zip(expected, predicted))
        fn = sum(y == label and p != label for y, p in zip(expected, predicted))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def development_labels(dataset: Path, teacher_dir: Path, run_examples):
    candidates = read_inputs(dataset / "development.jsonl")
    used_ids = {item.id for item in run_examples}
    used_texts = {_norm(item.text) for item in run_examples}
    if any(item.id in used_ids or _norm(item.text) in used_texts for item in candidates):
        raise ValueError("development questions overlap the scored run")
    teacher = ReplayTeacher(teacher_dir)
    released = []
    for item in candidates:
        try:
            label = teacher.query([item])[0]
        except TeacherError as exc:
            if not str(exc).startswith("No matching annotation"):
                raise
            continue
        released.append((item, label.teacher_label, label.cost))
    if len(released) != 72 or len({_norm(item.text) for item, _, _ in released}) != 72:
        raise ValueError("expected 72 unique, independent labeled development questions")
    return released


class GemmaOrLRStudent:
    """Update every candidate, then choose the next batch's model on dev labels."""

    def __init__(self, gemma: GemmaOnlineStudent, lr: ValidationSelectedStudent,
                 validation):
        self.gemma, self.lr = gemma, lr
        self.validation = tuple(validation)
        self.selected_name: str | None = None
        self.selection_trace: list[dict] = []

    def fit(self, labeled_examples):
        pairs = tuple(labeled_examples)
        if {item.id for item, _ in pairs} & {item.id for item, _ in self.validation}:
            raise ValueError("selection validation entered student training")
        # Both trajectories advance even when one candidate is not currently used.
        lr_version = self.lr.fit(pairs)
        gemma_version = self.gemma.fit(pairs)
        items = [item for item, _ in self.validation]
        expected = [label for _, label in self.validation]
        gemma_predictions = self.gemma.predict(items)
        predicted = [row.label for row in gemma_predictions]
        gemma_row = {
            "name": "gemma", "version": gemma_version,
            "teacher_agreement": sum(a == b for a, b in zip(expected, predicted)) / len(expected),
            "teacher_macro_f1": _macro_f1(expected, predicted),
        }
        lr_row = next(row for row in self.lr.selection_trace[-1]["candidates"]
                      if row["name"] == self.lr.selected_name)
        # Exact ties choose LR to avoid paying Gemma inference for no measured gain.
        winner = max((lr_row, gemma_row), key=lambda row: (
            row["teacher_agreement"], row["teacher_macro_f1"],
            1 if row["name"] != "gemma" else 0))
        self.selected_name = winner["name"]
        self.selection_trace.append({
            "training_labels": len(pairs), "selected": winner["name"],
            "candidates": [*self.lr.selection_trace[-1]["candidates"], gemma_row],
        })
        return gemma_version if self.selected_name == "gemma" else lr_version

    def predict(self, examples):
        if self.selected_name is None:
            raise ValueError("fit before predict")
        return (self.gemma.predict(examples) if self.selected_name == "gemma"
                else self.lr.predict(examples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(7, 19, 41), required=True)
    parser.add_argument("--policy", choices=("confidence", "audit4"), default="confidence")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, model_path = args.repo.resolve(), args.model_path.resolve()
    if model_path.name != "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3":
        raise ValueError("Gemma model revision mismatch")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for the measured Gemma replay")
    torch.set_num_threads(6)
    run_seed = args.seed * 10000 + 200
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.mps.manual_seed(run_seed)
    dataset = repo / "artifacts" / f"trec-s{args.seed}"
    teacher_dir = repo / "artifacts" / "teacher" / "trec6"
    run_examples = read_inputs(dataset / "inputs.jsonl")
    if len(run_examples) != 4200:
        raise ValueError("expected 200 warmup and 4,000 scored questions")
    development = development_labels(dataset, teacher_dir, run_examples)
    validation = [(item, label) for item, label, _ in development]
    cache = repo / "artifacts" / "embeddings"
    lr = ValidationSelectedStudent(
        CachedEncoder(MiniLMEncoder(local_files_only=True), cache), validation,
        labels=LABELS, seed=args.seed,
        bge_encoder=CachedEncoder(BGEEncoder(local_files_only=True), cache))
    adapter = repo / "results" / "gemma3-lora-pilot" / f"s{args.seed}-n200-e5" / "adapter"
    checkpoint = json.loads((adapter.parent / "metrics.json").read_text())
    if checkpoint["training_size"] != 200 or checkpoint["epochs"] != 5:
        raise ValueError("Gemma warmup checkpoint mismatch")
    gemma = GemmaOnlineStudent(model_path=model_path, adapter_path=adapter, seed=args.seed)
    student = GemmaOrLRStudent(gemma, lr, validation)
    start = perf_counter()
    run = run_experiment(
        run_examples,
        config=BatchConfig(f"gemma-auto-s{args.seed}-{args.policy}", args.seed,
                           200, 200, 40, 4 if args.policy == "audit4" else 0),
        student_factory=lambda: student,
        teacher_factory=lambda: ReplayTeacher(teacher_dir),
        policy=MixedAuditPolicy(200) if args.policy == "audit4" else ConfidencePolicy(200))
    elapsed = perf_counter() - start
    truth = {row["id"]: row["label"] for row in
             map(json.loads, (dataset / "scorer" / "truth.jsonl").read_text().splitlines())}
    metrics = evaluate(run, truth)
    if metrics["warmup_queries"] != 200 or metrics["stream_queries"] != 800:
        raise ValueError("teacher budget changed")
    if len(student.selection_trace) != 21 or len(run.training_events) != 21:
        raise ValueError("one selection per warmup/update expected")
    choices = [row["selected"] for row in student.selection_trace[:-1]]
    metrics.update({
        "selection_validation_teacher_calls": len(development),
        "selection_validation_teacher_cost_usd": sum(cost for _, _, cost in development),
        "selected_batches": dict(Counter(choices)),
        "selected_on_unused_final_fit": student.selection_trace[-1]["selected"],
        "candidate_online_fit_seconds": sum(t.fit_ms for t in run.batch_timings[1:]) / 1000,
        "gemma_and_lr_selection_replay_seconds": elapsed,
        "warmup_gemma_train_seconds_historical": checkpoint["train_wall_seconds"],
        "cost_scope": "teacher token estimate excludes Gemma/LR compute; dev labels charged separately",
        "physical_teacher_api_calls_during_replay": 0,
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "selection_trace.json").write_text(json.dumps(student.selection_trace, indent=2) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "scope": "exploratory causal student selection; Gemma LoRA versus three LR candidates",
        "seed": args.seed, "policy": args.policy,
        "model_id": "google/gemma-3-270m-it", "revision": model_path.name,
        "gemma_adapter_sha256": _digest(adapter / "adapter_model.safetensors"),
        "teacher_ledger_sha256": _digest(teacher_dir / "ledger.jsonl"),
        "dataset_inputs_sha256": _digest(dataset / "inputs.jsonl"),
        "development_ids": [item.id for item, _, _ in development],
        "selection_metric": "development teacher agreement, then teacher macro F1, then LR tie break",
        "training": "all candidates update on cumulative released teacher labels after every batch",
        "development_labels_disjoint_from_training_and_scoring": True,
        "physical_teacher_api_calls_during_replay": 0,
    }, indent=2) + "\n")
    print(json.dumps({"seed": args.seed, "policy": args.policy,
                      "returned_accuracy": metrics["returned_accuracy"],
                      "student_accuracy_before_feedback": metrics["student_accuracy_before_feedback"],
                      "teacher_calls": metrics["warmup_queries"] + metrics["stream_queries"],
                      "development_calls": len(development),
                      "selected_batches": metrics["selected_batches"],
                      "replay_seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
