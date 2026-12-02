"""One-order Gemma 3 270M LoRA pilot using the frozen DeepSeek TREC labels.

Run from the repository root with a local, license-authorized Gemma snapshot.
The official test and gold calibration labels are evaluation only. This pilot
does not alter the chronological JIT student routing or its formal results.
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
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from examples.run_student_ladder import normalized, official_test, scores, truth
from src.data.trec import LABELS, read_inputs
from src.teacher import ReplayTeacher
from src.teacher.deepseek import TeacherError


MODEL_ID = "google/gemma-3-270m-it"
MODEL_REVISION = "ac82b4e820549b854eebf28ce6dedaf9fdfa17b3"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(model, tokenizer, texts: list[str], expected: list[str], *,
             device: str, max_length: int, clean_mask: list[bool] | None = None,
             batch_size: int = 16) -> tuple[dict, list[str]]:
    model.eval()
    predictions: list[str] = []
    with torch.inference_mode():
        for offset in range(0, len(texts), batch_size):
            batch = tokenizer(texts[offset:offset + batch_size], padding=True,
                              truncation=True, max_length=max_length,
                              return_tensors="pt").to(device)
            logits = model(**batch).logits
            predictions.extend(LABELS[i] for i in logits.argmax(-1).tolist())
    return scores(expected, predictions, clean_mask), predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-size", type=int, choices=(200, 1000), required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--output", type=Path, default=Path("results/gemma3-lora-pilot"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 8:
        raise ValueError("positive epochs and batch size, max length >= 8 required")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; explicitly choose --device cpu if intended")
    torch.set_num_threads(6)
    run_seed = args.seed * 10000 + args.train_size
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if args.device == "mps":
        torch.mps.manual_seed(run_seed)

    split = args.artifacts / f"trec-s{args.seed}"
    train_examples = read_inputs(split / "inputs.jsonl")[:args.train_size]
    if len(train_examples) != args.train_size:
        raise ValueError("insufficient training examples")
    teacher = ReplayTeacher(args.teacher_cache)
    train_labels = [row.teacher_label for row in teacher.query(train_examples)]
    if any(label not in LABELS for label in train_labels):
        raise ValueError("unexpected teacher label")
    development = read_inputs((args.artifacts / "trec-s7") / "development.jsonl")
    dev_pairs = []
    for example in development:
        try:
            dev_pairs.append((example, teacher.query([example])[0].teacher_label))
        except TeacherError as exc:
            if not str(exc).startswith("No matching annotation"):
                raise
    if len(dev_pairs) != 72 or {x.id for x in train_examples} & {x.id for x, _ in dev_pairs}:
        raise ValueError("expected 72 disjoint teacher-labeled development examples")
    calibration_examples = read_inputs((args.artifacts / "trec-s7") / "calibration.jsonl")
    calibration_truth = truth((args.artifacts / "trec-s7") / "scorer" / "calibration.jsonl")
    calibration_labels = [calibration_truth[x.id] for x in calibration_examples]
    if len(calibration_labels) != 100 or {x.id for x in train_examples} & {x.id for x in calibration_examples}:
        raise ValueError("expected 100 disjoint gold calibration examples")
    config = json.loads(Path("configs/trec_student_ladder.json").read_text())
    test_path = args.artifacts / "raw" / "TREC_10.label"
    test_texts, test_labels = official_test(test_path, config["test_sha256"])
    all_train_texts = {normalized(line.split(" ", 1)[1]) for line in
                       (args.artifacts / "raw" / "train_5500.label").read_text(encoding="latin-1").splitlines()}
    clean_mask = [normalized(text) not in all_train_texts for text in test_texts]
    if sum(clean_mask) != 489:
        raise ValueError("unexpected official-test overlap count")

    model_path = args.model_path.resolve()
    if model_path.name != MODEL_REVISION:
        raise ValueError("model path must be the pinned Gemma revision")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=len(LABELS), dtype=torch.float32,
        local_files_only=True, trust_remote_code=False, attn_implementation="eager")
    model.config.id2label = {i: label for i, label in enumerate(LABELS)}
    model.config.label2id = {label: i for i, label in enumerate(LABELS)}
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], modules_to_save=["score"],
        task_type=TaskType.SEQ_CLS))
    trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total_parameters = sum(param.numel() for param in model.parameters())
    model.to(args.device)
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad),
                                  lr=5e-4, weight_decay=0.01)
    label_index = {label: i for i, label in enumerate(LABELS)}
    loss_curve = []
    start = perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = np.random.default_rng(run_seed + epoch).permutation(args.train_size)
        losses = []
        for offset in range(0, args.train_size, args.batch_size):
            indices = order[offset:offset + args.batch_size]
            batch = tokenizer([train_examples[i].text for i in indices], padding=True,
                              truncation=True, max_length=args.max_length,
                              return_tensors="pt").to(args.device)
            targets = torch.tensor([label_index[train_labels[i]] for i in indices],
                                   dtype=torch.long, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=targets).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        loss_curve.append(float(np.mean(losses)))
        print(f"epoch {epoch + 1}/{args.epochs} mean_loss={loss_curve[-1]:.4f} elapsed={perf_counter()-start:.1f}s", flush=True)
    train_seconds = perf_counter() - start
    eval_start = perf_counter()
    dev_scores, dev_predictions = evaluate(model, tokenizer, [x.text for x, _ in dev_pairs],
                                           [y for _, y in dev_pairs], device=args.device,
                                           max_length=args.max_length)
    cal_scores, cal_predictions = evaluate(model, tokenizer, [x.text for x in calibration_examples],
                                           calibration_labels, device=args.device,
                                           max_length=args.max_length)
    test_scores, test_predictions = evaluate(model, tokenizer, test_texts, test_labels,
                                             clean_mask=clean_mask, device=args.device,
                                             max_length=args.max_length)
    eval_seconds = perf_counter() - eval_start
    out = args.output / f"s{args.seed}-n{args.train_size}-e{args.epochs}"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter", safe_serialization=True)
    result = {
        "scope": "one-order fixed-heldout pilot; no online JIT routing",
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_local_config_sha256": digest(model_path / "config.json"),
        "teacher_ledger_sha256": digest(args.teacher_cache / "ledger.jsonl"),
        "test_sha256": digest(test_path), "seed": args.seed,
        "training_size": args.train_size, "epochs": args.epochs,
        "batch_size": args.batch_size, "max_length": args.max_length,
        "device": args.device, "lora_rank": 8, "lora_alpha": 16,
        "lora_targets": ["q_proj", "v_proj"],
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "train_wall_seconds": train_seconds, "evaluation_wall_seconds": eval_seconds,
        "epoch_mean_train_loss": loss_curve,
        "teacher_validation": dev_scores, "calibration": cal_scores,
        "test": test_scores, "test_rows_without_train_text_overlap": sum(clean_mask),
        "predictions": {"teacher_validation": dev_predictions,
                        "calibration": cal_predictions, "test": test_predictions},
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("training_size", "train_wall_seconds", "trainable_parameters",
                                                "teacher_validation", "calibration", "test")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
