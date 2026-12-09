"""Causal, batched Gemma LoRA JIT replay against the frozen TREC ledger.

No API is called. The runner reveals teacher labels only for the selected IDs.
The 200-label warmup checkpoint was trained by run_gemma_lora_pilot.py for five
epochs. Each subsequent fit is one warm-start epoch over all labels available
after the current batch. The scorer reads truth only after run_experiment ends.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.contracts import Prediction
from src.data.trec import LABELS, read_inputs
from src.evaluation.metrics import evaluate
from src.policies.audit import (ConfidencePolicy, ConservedAuditBudgetPolicy,
                                MixedAuditPolicy, UniformRandomPolicy)
from src.runner import BatchConfig, run_experiment
from src.teacher import ReplayTeacher


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GemmaOnlineStudent:
    def __init__(self, *, model_path: Path, adapter_path: Path, seed: int,
                 batch_size: int = 8, max_length: int = 64):
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS required for this measured campaign")
        self.seed = seed
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = "mps"
        self.fit_count = 0
        self.losses = []
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
        self.tokenizer.padding_side = "right"
        base = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=len(LABELS), dtype=torch.float32,
            local_files_only=True, trust_remote_code=False,
            attn_implementation="eager")
        base.config.id2label = {i: label for i, label in enumerate(LABELS)}
        base.config.label2id = {label: i for i, label in enumerate(LABELS)}
        self.model = PeftModel.from_pretrained(
            base, adapter_path, is_trainable=True, local_files_only=True)
        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=5e-4, weight_decay=0.01)
        self.label_index = {label: i for i, label in enumerate(LABELS)}

    def fit(self, labeled_examples):
        # The loaded adapter is exactly the five-epoch 200-label warmup model.
        if self.fit_count == 0:
            if len(labeled_examples) != 200:
                raise ValueError("warmup checkpoint expects exactly 200 labels")
            self.fit_count += 1
            return "gemma-warmup-200"
        self.model.train()
        order = np.random.default_rng(self.seed * 10000 + 200 + self.fit_count).permutation(
            len(labeled_examples))
        losses = []
        for offset in range(0, len(order), self.batch_size):
            indices = order[offset:offset + self.batch_size]
            batch = self.tokenizer(
                [labeled_examples[i][0].text for i in indices], padding=True,
                truncation=True, max_length=self.max_length,
                return_tensors="pt").to(self.device)
            targets = torch.tensor(
                [self.label_index[labeled_examples[i][1]] for i in indices],
                dtype=torch.long, device=self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.model(**batch, labels=targets).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            losses.append(float(loss.detach().cpu()))
        self.losses.append(float(np.mean(losses)))
        self.fit_count += 1
        return f"gemma-after-batch-{self.fit_count - 1}"

    def predict(self, examples):
        self.model.eval()
        results = []
        with torch.inference_mode():
            for offset in range(0, len(examples), 16):
                group = examples[offset:offset + 16]
                batch = self.tokenizer(
                    [x.text for x in group], padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt").to(self.device)
                probs = torch.softmax(self.model(**batch).logits, dim=-1).cpu().tolist()
                for item, row in zip(group, probs):
                    best = int(np.argmax(row))
                    results.append(Prediction(
                        item.id, LABELS[best], row[best], dict(zip(LABELS, row)),
                        "gemma-warmup-200" if self.fit_count == 1 else
                        f"gemma-after-batch-{self.fit_count - 1}"))
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--policy", choices=("confidence", "audit4", "audit10", "random",
                                             "conserved_audit4"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    model_path = args.model_path.resolve()
    if model_path.name != "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3":
        raise ValueError("unexpected Gemma revision")
    adapter = repo / "results" / "gemma3-lora-pilot" / f"s{args.seed}-n200-e5" / "adapter"
    checkpoint_metrics = json.loads((adapter.parent / "metrics.json").read_text())
    if checkpoint_metrics["training_size"] != 200 or checkpoint_metrics["epochs"] != 5:
        raise ValueError("warmup checkpoint mismatch")
    dataset = repo / "artifacts" / f"trec-s{args.seed}"
    teacher_dir = repo / "artifacts" / "teacher" / "trec6"
    examples = read_inputs(dataset / "inputs.jsonl")
    if len(examples) != 4200:
        raise ValueError("expected 200 warmup + 4000 stream")
    torch.set_num_threads(6)
    run_seed = args.seed * 10000 + 200
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.mps.manual_seed(run_seed)
    policy = {"confidence": ConfidencePolicy(200),
              "audit4": MixedAuditPolicy(200),
              "audit10": MixedAuditPolicy(200),
              "conserved_audit4": ConservedAuditBudgetPolicy(
                  200, batches=20, stream_budget=800),
              "random": UniformRandomPolicy(200)}[args.policy]
    audits = {"confidence": 0, "audit4": 4, "audit10": 10, "random": 0,
              "conserved_audit4": 4}[args.policy]
    student = GemmaOnlineStudent(model_path=model_path, adapter_path=adapter, seed=args.seed)
    start = perf_counter()
    result = run_experiment(
        examples,
        config=BatchConfig(f"gemma-online-s{args.seed}-{args.policy}", args.seed, 200, 200,
                           80 if args.policy == "conserved_audit4" else 40, audits),
        student_factory=lambda: student,
        teacher_factory=lambda: ReplayTeacher(teacher_dir), policy=policy)
    replay_seconds = perf_counter() - start
    truth = {row["id"]: row["label"] for row in
             map(json.loads, (dataset / "scorer" / "truth.jsonl").read_text().splitlines())}
    metrics = evaluate(result, truth)
    if (metrics["warmup_queries"] != 200 or metrics["stream_queries"] != 800 or
            len(result.training_events) != student.fit_count or
            len(result.training_events) != 21):
        raise ValueError("causal replay or budget invariant failed")
    metrics["cost_scope"] = "teacher token estimate only; Gemma MPS compute measured as wall seconds"
    metrics["gemma_training_seconds_online"] = sum(t.fit_ms for t in result.batch_timings[1:]) / 1000
    metrics["gemma_training_seconds_warmup_historical"] = checkpoint_metrics["train_wall_seconds"]
    metrics["gemma_inference_seconds"] = sum(t.predict_ms for t in result.batch_timings[1:]) / 1000
    metrics["gemma_replay_wall_seconds"] = replay_seconds
    metrics["gemma_training_loss_by_update"] = student.losses
    metrics["online_retraining_count"] = len(result.training_events) - 1
    metadata = {
        "scope": "causal batchwise online Gemma LoRA replay, three-seed campaign",
        "seed": args.seed, "policy": args.policy,
        "model_id": "google/gemma-3-270m-it", "revision": model_path.name,
        "model_config_sha256": sha256(model_path / "config.json"),
        "warmup_adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
        "warmup_checkpoint_metrics_sha256": sha256(adapter.parent / "metrics.json"),
        "teacher_ledger_sha256": sha256(teacher_dir / "ledger.jsonl"),
        "dataset_inputs_sha256": sha256(dataset / "inputs.jsonl"),
        "device": "mps", "warmup_epochs": 5, "online_epochs_per_batch": 1,
        "training_data": "all cumulative teacher-revealed labels; no student pseudo-labels",
        "optimizer": "AdamW lr=5e-4 weight_decay=0.01, new at online start, retained across online updates",
        "lora_rank": 8, "lora_alpha": 16, "lora_targets": ["q_proj", "v_proj"],
        "train_batch_size": 8, "predict_batch_size": 16, "max_length": 64,
        "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "numpy")},
        "physical_teacher_api_calls_during_replay": 0,
        "stream_teacher_budget": 800,
        "per_batch_query_cap": 80 if args.policy == "conserved_audit4" else 40,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    if args.policy == "conserved_audit4":
        (args.out / "budget_trace.json").write_text(json.dumps(policy.trace, indent=2) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False) + "\n")
    (args.out / "manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    student.model.save_pretrained(args.out / "final_adapter", safe_serialization=True)
    print(json.dumps({"seed": args.seed, "policy": args.policy,
                      "student_accuracy": metrics["student_accuracy_before_feedback"],
                      "returned_accuracy": metrics["returned_accuracy"],
                      "teacher_calls": 1000, "student_share": 0.8,
                      "train_online_s": metrics["gemma_training_seconds_online"],
                      "online_fits": metrics["online_retraining_count"],
                      "inference_s": metrics["gemma_inference_seconds"],
                      "replay_s": replay_seconds}), flush=True)


if __name__ == "__main__":
    main()
