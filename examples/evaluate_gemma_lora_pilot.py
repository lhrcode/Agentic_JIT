"""Causally replay a frozen Gemma LoRA checkpoint on later TREC requests.

The adapter trains on the first N teacher-labeled requests. This evaluator
uses no future labels until after it has fixed predictions and low-confidence
teacher choices. It does not retrain within the remaining stream.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from examples.run_gemma_lora_pilot import MODEL_REVISION, normalized, truth
from src.data.trec import LABELS, read_inputs
from src.teacher import ReplayTeacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--pilot-root", type=Path, default=Path("results/gemma3-lora-pilot"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-size", type=int, choices=(200, 1000), required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(6)
    model_path = args.model_path.resolve()
    if model_path.name != MODEL_REVISION:
        raise ValueError("model revision does not match the pinned Gemma snapshot")
    run = args.pilot_root / f"s{args.seed}-n{args.train_size}-e{args.epochs}"
    prior = json.loads((run / "metrics.json").read_text())
    if prior["model_revision"] != MODEL_REVISION or prior["training_size"] != args.train_size:
        raise ValueError("adapter metadata does not match this replay")
    split = args.artifacts / f"trec-s{args.seed}"
    inputs = read_inputs(split / "inputs.jsonl")
    if len(inputs) != 4200:
        raise ValueError("expected 200 warmup and 4000 scored requests")
    ground = truth(split / "scorer" / "truth.jsonl")
    teacher = ReplayTeacher(args.teacher_cache)
    future = inputs[args.train_size:]
    future_labels = teacher.query(future)
    teacher_prefix = teacher.query(inputs[200:args.train_size]) if args.train_size > 200 else []
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    base = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=len(LABELS), dtype=torch.float32,
        local_files_only=True, trust_remote_code=False, attn_implementation="eager")
    base.config.id2label = {i: label for i, label in enumerate(LABELS)}
    base.config.label2id = {label: i for i, label in enumerate(LABELS)}
    model = PeftModel.from_pretrained(base, run / "adapter", is_trainable=False).to(args.device)
    model.eval()
    predictions = []
    confidences = []
    start = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(future), 16):
            batch = tokenizer([x.text for x in future[offset:offset + 16]], padding=True,
                              truncation=True, max_length=prior["max_length"],
                              return_tensors="pt").to(args.device)
            probabilities = torch.softmax(model(**batch).logits.float(), dim=-1)
            values, ids = probabilities.max(dim=-1)
            confidences.extend(values.cpu().tolist())
            predictions.extend(LABELS[i] for i in ids.cpu().tolist())
    inference_seconds = perf_counter() - start
    if len(predictions) != len(future) or len(future) % 200:
        raise ValueError("incomplete future prediction horizon")
    chosen = set()
    for start_idx in range(0, len(future), 200):
        chosen.update(sorted(range(start_idx, start_idx + 200),
                             key=lambda i: (confidences[i], i))[:40])
    routed = [future_labels[i].teacher_label if i in chosen else predictions[i]
              for i in range(len(future))]
    future_truth = [ground[x.id] for x in future]
    future_teacher = [x.teacher_label for x in future_labels]
    future_student_correct = sum(a == b for a, b in zip(predictions, future_truth))
    future_routed_correct = sum(a == b for a, b in zip(routed, future_truth))
    prefix_correct = sum(row.teacher_label == ground[example.id]
                         for example, row in zip(inputs[200:args.train_size], teacher_prefix))
    teacher_scored = teacher.query(inputs[200:])
    teacher_scored_correct = sum(row.teacher_label == ground[example.id]
                                 for example, row in zip(inputs[200:], teacher_scored))
    overlap = {normalized(x.text) for x in inputs[:args.train_size]}
    fresh = [normalized(x.text) not in overlap for x in future]
    result = {
        "scope": "frozen one-time Gemma LoRA compilation, then 40 lowest-confidence teacher queries per future batch; no future retraining",
        "seed": args.seed, "training_size": args.train_size, "epochs": args.epochs,
        "future_scored_requests": len(future), "future_teacher_calls": len(chosen),
        "total_teacher_calls_including_training": args.train_size + len(chosen),
        "student_share_of_all_4000_scored_requests": (len(future) - len(chosen)) / 4000,
        "future_student_accuracy": future_student_correct / len(future),
        "future_routed_accuracy": future_routed_correct / len(future),
        "overall_4000_returned_accuracy": (prefix_correct + future_routed_correct) / 4000,
        "always_teacher_4000_accuracy": teacher_scored_correct / 4000,
        "future_teacher_accuracy": sum(a == b for a, b in zip(future_teacher, future_truth)) / len(future),
        "future_student_accuracy_without_training_text_overlap":
            sum(a == b for a, b, keep in zip(predictions, future_truth, fresh) if keep) / sum(fresh),
        "future_rows_without_training_text_overlap": sum(fresh),
        "inference_wall_seconds": inference_seconds,
        "teacher_fixed_student_errors": sum(predictions[i] != future_truth[i] and routed[i] == future_truth[i] for i in chosen),
        "teacher_introduced_errors": sum(predictions[i] == future_truth[i] and routed[i] != future_truth[i] for i in chosen),
        "selected_teacher_api_usd_estimate": sum(future_labels[i].cost for i in chosen),
        "records": [{"id": x.id, "student": predictions[i], "confidence": confidences[i],
                     "teacher": future_teacher[i], "gold": future_truth[i],
                     "teacher_queried": i in chosen, "returned": routed[i]}
                    for i, x in enumerate(future)]
    }
    (run / "future_stream.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
