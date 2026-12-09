"""Exploratory Banking77 Gemma 3 270M LoRA and feedback-triggered JIT replay.

Requires a local authorized model snapshot and the frozen Banking77 DeepSeek
ledger. No live API requests are made. Gold labels enter only after replay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from examples.banking77_jit import config as teacher_config, read_jsonl
from src.contracts import Prediction
from src.evaluation import evaluate
from src.policies import MixedAuditPolicy
from src.runner import BatchConfig, run_experiment
from src.runner.triggers import AuditDisagreementTrigger, PeriodicTrainingTrigger
from src.teacher import ReplayTeacher
from src.teacher.__main__ import read_examples


REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"
MODEL_ID = "google/gemma-3-270m-it"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_seed(seed: int) -> None:
    torch.set_num_threads(6)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def base_and_tokenizer(model_path: Path, labels: tuple[str, ...]):
    if model_path.name != REVISION:
        raise ValueError("Gemma revision must be pinned")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True,
                                              trust_remote_code=False)
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=len(labels), dtype=torch.float32,
        local_files_only=True, trust_remote_code=False,
        attn_implementation="eager")
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {label: i for i, label in enumerate(labels)}
    return model, tokenizer


def train_epoch(model, tokenizer, optimizer, examples, labels, label_index,
                *, seed: int, batch_size: int = 8, max_length: int = 128) -> float:
    model.train()
    order = np.random.default_rng(seed).permutation(len(examples))
    losses = []
    for offset in range(0, len(order), batch_size):
        indices = order[offset:offset + batch_size]
        encoded = tokenizer([examples[i].text for i in indices], padding=True,
                            truncation=True, max_length=max_length,
                            return_tensors="pt").to("mps")
        target = torch.tensor([label_index[labels[i]] for i in indices],
                              dtype=torch.long, device="mps")
        optimizer.zero_grad(set_to_none=True)
        loss = model(**encoded, labels=target).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def predict(model, tokenizer, examples, labels, version: str, *, max_length: int = 128):
    model.eval()
    output = []
    with torch.inference_mode():
        for offset in range(0, len(examples), 16):
            group = examples[offset:offset + 16]
            encoded = tokenizer([item.text for item in group], padding=True,
                                truncation=True, max_length=max_length,
                                return_tensors="pt").to("mps")
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
            for item, row in zip(group, probs):
                winner = int(np.argmax(row))
                output.append(Prediction(item.id, labels[winner], float(row[winner]),
                                         dict(zip(labels, (float(x) for x in row))), version))
    return output


class OnlineGemma:
    def __init__(self, model_path: Path, adapter: Path, labels: tuple[str, ...], seed: int):
        base, self.tokenizer = base_and_tokenizer(model_path, labels)
        self.model = PeftModel.from_pretrained(base, adapter, is_trainable=True,
                                              local_files_only=True).to("mps")
        self.optimizer = torch.optim.AdamW(
            (param for param in self.model.parameters() if param.requires_grad),
            lr=5e-4, weight_decay=0.01)
        self.labels, self.seed = labels, seed
        self.label_index = {label: i for i, label in enumerate(labels)}
        self.fit_count = 0
        self.losses = []

    def fit(self, labeled_examples):
        if self.fit_count == 0:
            if len(labeled_examples) != 385:
                raise ValueError("expected the 385-label warmup adapter")
            self.fit_count = 1
            return "gemma-banking-warmup-385"
        examples, targets = zip(*labeled_examples)
        loss = train_epoch(self.model, self.tokenizer, self.optimizer,
                           examples, targets, self.label_index,
                           seed=self.seed * 10000 + self.fit_count)
        self.losses.append(loss)
        self.fit_count += 1
        return f"gemma-banking-update-{self.fit_count - 1}"

    def predict(self, examples):
        version = ("gemma-banking-warmup-385" if self.fit_count == 1 else
                   f"gemma-banking-update-{self.fit_count - 1}")
        return predict(self.model, self.tokenizer, examples, self.labels, version)


def warmup(args, labels: tuple[str, ...]) -> None:
    set_seed(args.seed * 10000 + 385)
    teacher = ReplayTeacher(args.teacher, teacher_config(args.dataset))
    examples = read_examples(args.dataset / "warmup.jsonl")
    targets = [row.teacher_label for row in teacher.query(examples)]
    if len(examples) != 385 or set(targets) - set(labels):
        raise ValueError("warmup labels do not match the closed task")
    model, tokenizer = base_and_tokenizer(args.model_path, labels)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
        task_type=TaskType.SEQ_CLS)).to("mps")
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=5e-4, weight_decay=0.01)
    index = {label: i for i, label in enumerate(labels)}
    start = perf_counter()
    losses = []
    for epoch in range(5):
        loss = train_epoch(model, tokenizer, optimizer, examples, targets, index,
                           seed=args.seed * 10000 + 385 + epoch)
        losses.append(loss)
        print(f"warmup epoch {epoch + 1}/5 loss={loss:.4f}", flush=True)
    elapsed = perf_counter() - start
    dev = read_examples(args.dataset / "development.jsonl")
    dev_target = [row.teacher_label for row in teacher.query(dev)]
    dev_preds = predict(model, tokenizer, dev, labels, "warmup")
    dev_agreement = sum(a.label == b for a, b in zip(dev_preds, dev_target)) / len(dev)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter", safe_serialization=True)
    metadata = {
        "scope": "one-seed exploratory warmup; development agreement is not final test quality",
        "model_id": MODEL_ID, "revision": REVISION, "seed": args.seed,
        "training_labels": 385, "warmup_epochs": 5, "batch_size": 8, "max_length": 128,
        "lora_rank": 8, "lora_alpha": 16, "lora_targets": ["q_proj", "v_proj"],
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": elapsed, "epoch_losses": losses,
        "development_teacher_agreement": dev_agreement,
        "teacher_ledger_sha256": digest(args.teacher / "ledger.jsonl"),
        "dataset_manifest_sha256": digest(args.dataset / "manifest.json"),
        "model_config_sha256": digest(args.model_path / "config.json"),
        "physical_teacher_api_calls": 0,
    }
    (args.out / "warmup.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"training_seconds": elapsed,
                      "development_teacher_agreement": dev_agreement}), flush=True)


def replay(args, labels: tuple[str, ...]) -> None:
    set_seed(args.seed * 10000 + 385)
    if args.trigger not in ("every", "audit"):
        raise ValueError("unknown trigger")
    checkpoint = json.loads((args.warmup / "warmup.json").read_text())
    if (checkpoint["seed"] != args.seed or checkpoint["training_labels"] != 385 or
            checkpoint["teacher_ledger_sha256"] != digest(args.teacher / "ledger.jsonl")):
        raise ValueError("warmup checkpoint provenance mismatch")
    student = OnlineGemma(args.model_path, args.warmup / "adapter", labels, args.seed)
    teacher = ReplayTeacher(args.teacher, teacher_config(args.dataset))
    warm = read_examples(args.dataset / "warmup.jsonl")
    stream = read_examples(args.dataset / f"stream-s{args.seed}.jsonl")
    trigger = (PeriodicTrainingTrigger(1) if args.trigger == "every"
               else AuditDisagreementTrigger())
    result = run_experiment(
        warm + stream,
        config=BatchConfig(f"banking77-gemma-s{args.seed}-{args.trigger}",
                           args.seed, 385, 154, 30, 3),
        student_factory=lambda: student, teacher_factory=lambda: teacher,
        policy=MixedAuditPolicy(154), retrain_decider=trigger)
    truth = {row["id"]: row["label"] for row in
             read_jsonl(args.dataset / "scorer" / "warmup.jsonl") +
             read_jsonl(args.dataset / "scorer" / "stream.jsonl")}
    metrics = evaluate(result, truth)
    if metrics["warmup_queries"] != 385 or metrics["stream_queries"] != 300:
        raise ValueError("teacher budget changed")
    metrics.update({
        "online_retraining_count": len(result.training_events) - 1,
        "training_trigger": args.trigger,
        "warmup_training_seconds": checkpoint["training_seconds"],
        "online_training_seconds": sum(t.fit_ms for t in result.batch_timings[1:]) / 1000,
        "stream_inference_seconds": sum(t.predict_ms for t in result.batch_timings[1:]) / 1000,
        "online_fit_losses": student.losses,
        "physical_teacher_api_calls_during_replay": 0,
    })
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(json.dumps(result.to_dict()) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "scope": "exploratory one-seed causal Banking77 Gemma LoRA replay",
        "seed": args.seed, "trigger": args.trigger, "model_id": MODEL_ID,
        "revision": REVISION, "teacher_ledger_sha256": digest(args.teacher / "ledger.jsonl"),
        "warmup_adapter_sha256": digest(args.warmup / "adapter" / "adapter_model.safetensors"),
        "dataset_manifest_sha256": digest(args.dataset / "manifest.json"),
        "policy": "27 lowest confidence + 3 random audits per 154 request batch",
        "training_data": "all cumulative teacher-revealed labels; no student pseudo-labels",
        "warmup_epochs": 5, "online_epochs_per_fit": 1,
        "score_truth_loaded_after_replay": True,
    }, indent=2) + "\n")
    student.model.save_pretrained(args.out / "final_adapter", safe_serialization=True)
    print(json.dumps({"seed": args.seed, "trigger": args.trigger,
                      "returned_accuracy": metrics["returned_accuracy"],
                      "student_accuracy": metrics["student_accuracy_before_feedback"],
                      "teacher_calls": 685,
                      "online_fits": metrics["online_retraining_count"],
                      "online_train_s": metrics["online_training_seconds"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("warmup", "replay"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/banking77"))
    parser.add_argument("--teacher", type=Path,
                        default=Path("artifacts/teacher/banking77-deepseek-v2"))
    parser.add_argument("--warmup", type=Path, default=Path("results/banking77-gemma/s7-warmup"))
    parser.add_argument("--trigger", choices=("every", "audit"), default="every")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal MPS is required for this measured comparison")
    args.model_path = args.model_path.resolve()
    labels = tuple(json.loads((args.dataset / "categories.json").read_text()))
    if len(labels) != 77 or len(set(labels)) != 77:
        raise ValueError("expected 77 Banking77 labels")
    if args.command == "warmup":
        args.out = args.out or args.warmup
        warmup(args, labels)
    else:
        args.out = args.out or Path(f"results/banking77-gemma/s{args.seed}-{args.trigger}")
        replay(args, labels)


if __name__ == "__main__":
    main()
