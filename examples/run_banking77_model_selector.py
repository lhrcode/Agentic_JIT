"""Exploratory causal Banking77 student selection including Gemma LoRA.

Each candidate sees only cumulative released DeepSeek labels. Independent
development teacher labels select the model for the next batch. No API calls.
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

from examples.banking77_jit import config as teacher_config, read_jsonl
from examples.run_banking77_gemma import OnlineGemma, REVISION
from examples.run_gemma_model_selector import GemmaOrLRStudent
from src.evaluation import evaluate
from src.policies import MixedAuditPolicy
from src.runner import BatchConfig, run_experiment
from src.student import BGEEncoder, CachedEncoder, MiniLMEncoder, ValidationSelectedStudent
from src.teacher import ReplayTeacher
from src.teacher.__main__ import read_examples


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(7, 19, 41), default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, model_path = args.repo.resolve(), args.model_path.resolve()
    if model_path.name != REVISION or not torch.backends.mps.is_available():
        raise RuntimeError("pinned Gemma revision and Apple MPS required")
    torch.set_num_threads(6)
    run_seed = args.seed * 10000 + 385
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.mps.manual_seed(run_seed)
    dataset = repo / "artifacts" / "banking77"
    teacher_dir = repo / "artifacts" / "teacher" / "banking77-deepseek-v2"
    labels = tuple(json.loads((dataset / "categories.json").read_text()))
    if len(labels) != 77:
        raise ValueError("expected 77 closed labels")
    warm = read_examples(dataset / "warmup.jsonl")
    stream = read_examples(dataset / f"stream-s{args.seed}.jsonl")
    dev = read_examples(dataset / "development.jsonl")
    if len(warm) != 385 or len(stream) != 1540 or len(dev) != 154:
        raise ValueError("unexpected Banking77 split sizes")
    if ({item.id for item in dev} & {item.id for item in warm + stream} or
            {_norm(item.text) for item in dev} & {_norm(item.text) for item in warm + stream}):
        raise ValueError("development data overlaps warmup or stream")
    teacher = ReplayTeacher(teacher_dir, teacher_config(dataset))
    dev_answers = teacher.query(dev)
    validation = list(zip(dev, (row.teacher_label for row in dev_answers)))
    cache = repo / "artifacts" / "banking77-embeddings"
    lr = ValidationSelectedStudent(
        CachedEncoder(MiniLMEncoder(local_files_only=True), cache), validation,
        labels=labels, seed=args.seed,
        bge_encoder=CachedEncoder(BGEEncoder(local_files_only=True), cache),
        bge_balanced=True)
    warmup = repo / "results" / "banking77-gemma" / f"s{args.seed}-warmup"
    warmup_metadata = json.loads((warmup / "warmup.json").read_text())
    if (warmup_metadata["seed"] != args.seed or
            warmup_metadata["teacher_ledger_sha256"] != _digest(teacher_dir / "ledger.jsonl")):
        raise ValueError("Banking77 Gemma warmup provenance mismatch")
    gemma = OnlineGemma(model_path, warmup / "adapter", labels, args.seed)
    student = GemmaOrLRStudent(gemma, lr, validation)
    start = perf_counter()
    run = run_experiment(
        warm + stream,
        config=BatchConfig(f"banking77-auto-s{args.seed}", args.seed, 385, 154, 30, 3),
        student_factory=lambda: student,
        teacher_factory=lambda: ReplayTeacher(teacher_dir, teacher_config(dataset)),
        policy=MixedAuditPolicy(154))
    elapsed = perf_counter() - start
    truth = {row["id"]: row["label"] for row in
             read_jsonl(dataset / "scorer" / "warmup.jsonl") +
             read_jsonl(dataset / "scorer" / "stream.jsonl")}
    metrics = evaluate(run, truth)
    if (metrics["warmup_queries"] != 385 or metrics["stream_queries"] != 300 or
            len(student.selection_trace) != 11):
        raise ValueError("teacher budget or selection count changed")
    metrics.update({
        "selection_validation_teacher_calls": len(dev_answers),
        "selection_validation_teacher_cost_usd": sum(row.cost for row in dev_answers),
        "selected_batches": dict(Counter(row["selected"] for row in student.selection_trace[:-1])),
        "selected_on_unused_final_fit": student.selection_trace[-1]["selected"],
        "gemma_and_lr_selection_replay_seconds": elapsed,
        "historical_gemma_warmup_seconds": warmup_metadata["training_seconds"],
        "physical_teacher_api_calls_during_replay": 0,
        "cost_scope": "teacher token estimate excludes Gemma/LR compute; dev labels charged separately",
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(json.dumps(run.to_dict(), ensure_ascii=False) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "selection_trace.json").write_text(json.dumps(student.selection_trace, indent=2) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "scope": "one-seed exploratory causal Gemma/MiniLM/BGE student selection",
        "seed": args.seed, "model_id": "google/gemma-3-270m-it", "revision": REVISION,
        "teacher_ledger_sha256": _digest(teacher_dir / "ledger.jsonl"),
        "gemma_warmup_adapter_sha256": _digest(warmup / "adapter" / "adapter_model.safetensors"),
        "dataset_manifest_sha256": _digest(dataset / "manifest.json"),
        "selection_metric": "development teacher agreement, then teacher macro F1, then LR tie break",
        "selection_validation_ids": [item.id for item in dev],
        "training": "all candidates update on cumulative released teacher labels after every batch",
        "physical_teacher_api_calls_during_replay": 0,
    }, indent=2) + "\n")
    print(json.dumps({"seed": args.seed,
                      "returned_accuracy": metrics["returned_accuracy"],
                      "student_accuracy_before_feedback": metrics["student_accuracy_before_feedback"],
                      "teacher_calls": 685, "development_calls": 154,
                      "selected_batches": metrics["selected_batches"],
                      "replay_seconds": elapsed}), flush=True)


if __name__ == "__main__":
    main()
