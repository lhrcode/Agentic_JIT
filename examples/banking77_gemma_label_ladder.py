"""Offline Gemma LoRA label-count diagnostic on disjoint Banking77 test text.

Training prefixes mirror the existing BGE/MiniLM ladder. Counts above 685
exceed the online policy's label budget and are not online JIT results.
The official test truth is loaded only after fitting each model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from examples.banking77_jit import config as teacher_config, read_jsonl
from examples.evaluate_banking77_final_holdout import score
from examples.run_banking77_gemma import (REVISION, base_and_tokenizer,
                                          predict, set_seed, train_epoch)
from src.teacher import ReplayTeacher
from src.teacher.__main__ import read_examples


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--counts", type=int, nargs="+", default=[385, 770, 1155, 1925])
    parser.add_argument("--out", type=Path, default=Path("results/banking77-gemma-ladder/s7"))
    args = parser.parse_args()
    repo, model_path = args.repo.resolve(), args.model_path.resolve()
    if model_path.name != REVISION or not torch.backends.mps.is_available():
        raise RuntimeError("pinned Gemma revision and Apple MPS required")
    if args.seed not in (7, 19, 41) or set(args.counts) - {385, 770, 1155, 1925}:
        raise ValueError("use the predeclared label counts and request orders")
    dataset = repo / "artifacts" / "banking77"
    teacher_dir = repo / "artifacts" / "teacher" / "banking77-deepseek-v2"
    labels = tuple(json.loads((dataset / "categories.json").read_text()))
    warm = read_examples(dataset / "warmup.jsonl")
    stream = read_examples(dataset / f"stream-s{args.seed}.jsonl")
    holdout = read_examples(dataset / "holdout.jsonl")
    if len(warm) != 385 or len(stream) != 1540 or len(holdout) != 3079:
        raise ValueError("unexpected dataset sizes")
    teacher = ReplayTeacher(teacher_dir, teacher_config(dataset))
    ordered = warm + stream
    out = args.out if args.out.is_absolute() else repo / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for count in sorted(set(args.counts)):
        set_seed(args.seed * 10000 + count)
        if count == 385:
            adapter = repo / "results" / "banking77-gemma" / f"s{args.seed}-warmup" / "adapter"
            checkpoint = json.loads((adapter.parent / "warmup.json").read_text())
            if (checkpoint["training_labels"] != 385 or checkpoint["warmup_epochs"] != 5 or
                    checkpoint["teacher_ledger_sha256"] != digest(teacher_dir / "ledger.jsonl")):
                raise ValueError("warmup checkpoint provenance mismatch")
            base, tokenizer = base_and_tokenizer(model_path, labels)
            model = PeftModel.from_pretrained(base, adapter, is_trainable=False,
                                              local_files_only=True).to("mps")
            training_seconds = checkpoint["training_seconds"]
        else:
            subset = ordered[:count]
            teacher_labels = [row.teacher_label for row in teacher.query(subset)]
            base, tokenizer = base_and_tokenizer(model_path, labels)
            model = get_peft_model(base, LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
                task_type=TaskType.SEQ_CLS)).to("mps")
            optimizer = torch.optim.AdamW(
                (param for param in model.parameters() if param.requires_grad),
                lr=5e-4, weight_decay=0.01)
            label_index = {label: i for i, label in enumerate(labels)}
            start = perf_counter()
            for epoch in range(5):
                loss = train_epoch(model, tokenizer, optimizer, subset, teacher_labels,
                                   label_index, seed=args.seed * 10000 + count + epoch)
                print(json.dumps({"count": count, "epoch": epoch + 1,
                                  "train_loss": loss}), flush=True)
            training_seconds = perf_counter() - start
            adapter = out / f"n{count}-adapter"
            model.save_pretrained(adapter, safe_serialization=True)
        row = {"seed": args.seed, "teacher_labels": count, "training_epochs": 5,
               "training_seconds": training_seconds,
               "adapter_path": str(adapter),
               "adapter_sha256": digest(adapter / "adapter_model.safetensors")}
        rows.append(row)
        del model, base, tokenizer
        torch.mps.empty_cache()
    # Only after all fitting, open the scorer truth and evaluate fixed adapters.
    holdout_truth = {row["id"]: row["label"] for row in
                     read_jsonl(dataset / "scorer" / "holdout.jsonl")}
    if set(holdout_truth) != {item.id for item in holdout}:
        raise ValueError("official test truth mismatch")
    actual = [holdout_truth[item.id] for item in holdout]
    for row in rows:
        base, tokenizer = base_and_tokenizer(model_path, labels)
        model = PeftModel.from_pretrained(
            base, Path(row["adapter_path"]), is_trainable=False,
            local_files_only=True).to("mps")
        predictions = [prediction.label for prediction in
                       predict(model, tokenizer, holdout, labels,
                               f"gemma-bank-n{row['teacher_labels']}")]
        heldout = score(actual, predictions, labels)
        row["holdout"] = heldout
        print(json.dumps({"count": row["teacher_labels"],
                          "holdout_accuracy": heldout["accuracy"],
                          "holdout_macro_f1": heldout["macro_f1"]}), flush=True)
        del model, base, tokenizer
        torch.mps.empty_cache()
    summary = {
        "scope": "offline fixed-model label-count diagnostic, not a JIT online budget result",
        "seed": args.seed, "teacher_ledger_sha256": digest(teacher_dir / "ledger.jsonl"),
        "holdout_inputs_sha256": digest(dataset / "holdout.jsonl"),
        "training_prefix": "385 balanced warmup examples plus the first available stream examples in the selected order",
        "student_training_labels": "recorded DeepSeek labels only; original truth never used for fitting",
        "gold_used_only_for_scoring": True,
        "physical_teacher_api_calls": 0,
        "counts_above_685_exceed_online_policy_budget": True,
        "training_config": {"model_id": "google/gemma-3-270m-it", "revision": REVISION,
                            "lora_rank": 8, "lora_alpha": 16,
                            "lora_targets": ["q_proj", "v_proj"],
                            "classification_head_trainable": True,
                            "epochs": 5, "batch_size": 8, "max_length": 128,
                            "optimizer": "AdamW lr=5e-4 weight_decay=0.01"},
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
