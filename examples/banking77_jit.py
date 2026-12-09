"""77-way Banking77 JIT experiment with a bounded DeepSeek teacher ledger.

Prepare uses the authors' pinned CSVs. Annotation takes only unlabeled inputs;
ground truth is isolated under scorer/ and loaded only after causal replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.contracts import Example
from src.evaluation import evaluate
from src.policies import (ConfidencePolicy, ConservedAuditBudgetPolicy,
                          MixedAuditPolicy, UniformRandomPolicy)
from src.runner import BatchConfig, run_experiment
from src.runner.triggers import AuditDisagreementTrigger, PeriodicTrainingTrigger
from src.student import BGEEncoder, CachedEncoder, FrozenLogisticStudent, MiniLMEncoder
from src.teacher import AnnotationStore, BudgetLimits, DeepSeekTeacher, ReplayTeacher, TeacherConfig
from src.teacher.__main__ import read_examples

from examples.annotate_parallel import run_parallel


RAW_HASHES = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "categories.json": "53261da888122daf2d120d925458631d9619e15d82e56052e7a42e535ce32b63",
}
SOURCE_REVISION = "9d081458ff52e53cf7e848f414e6e9344e4e6696"
ANNOTATION_VERSION = "banking77-77-v2-2026-12-07"
TASK_DESCRIPTION = (
    "Classify this customer's banking support question by its primary intent. "
    "Choose the most specific permitted category; the snake_case category names "
    "describe the intended support workflow. If two categories appear related, "
    "use the one that best describes what the customer is asking to do or resolve. "
    "Copy the exact category spelling, including punctuation and capitalization; "
    "do not invent a shorter alias."
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prepare(args) -> None:
    for name, expected in RAW_HASHES.items():
        if digest(args.raw / name) != expected:
            raise ValueError(f"source hash changed: {name}")
    categories = tuple(json.loads((args.raw / "categories.json").read_text()))
    if len(categories) != 77 or len(set(categories)) != 77:
        raise ValueError("expected 77 unique categories")
    train = read_csv(args.raw / "train.csv")
    test = read_csv(args.raw / "test.csv")
    if len(train) != 10003 or len(test) != 3080:
        raise ValueError("source row count changed")
    if any(set(row) != {"text", "category"} or row["category"] not in categories
           or not row["text"].strip() for row in train + test):
        raise ValueError("invalid source row")
    # Keep one normalized text per source split and exclude train/test overlaps.
    test_unique = {}
    for index, row in enumerate(test):
        test_unique.setdefault(norm(row["text"]), (f"bank-test-{index:05d}", row))
    train_unique = {}
    for index, row in enumerate(train):
        key = norm(row["text"])
        if key not in test_unique:
            train_unique.setdefault(key, (f"bank-train-{index:05d}", row))
    groups = defaultdict(list)
    for uid, row in train_unique.values():
        groups[row["category"]].append((uid, row["text"], row["category"]))
    parts = {"development": [], "warmup": [], "stream": [], "holdout": []}
    for category in categories:
        group = groups[category]
        if len(group) < 27:
            raise ValueError(f"not enough examples for {category}")
        random.Random(269 + categories.index(category)).shuffle(group)
        parts["development"].extend(group[:2])
        parts["warmup"].extend(group[2:7])
        parts["stream"].extend(group[7:27])
    parts["holdout"] = [(uid, row["text"], row["category"]) for uid, row in test_unique.values()]
    for name, pairs in parts.items():
        write_jsonl(args.out / f"{name}.jsonl",
                    ({"id": uid, "text": text} for uid, text, _ in pairs))
        write_jsonl(args.out / "scorer" / f"{name}.jsonl",
                    ({"id": uid, "label": label} for uid, _, label in pairs))
    for seed in (7, 19, 41):
        order = parts["stream"].copy()
        random.Random(seed).shuffle(order)
        write_jsonl(args.out / f"stream-s{seed}.jsonl",
                    ({"id": uid, "text": text} for uid, text, _ in order))
    write_jsonl(args.out / "teacher-inputs.jsonl",
                ({"id": uid, "text": text} for name in ("development", "warmup", "stream")
                 for uid, text, _ in parts[name]))
    (args.out / "categories.json").write_text(json.dumps(categories, indent=2) + "\n")
    manifest = {"source": "PolyAI Banking77 official CSV", "revision": SOURCE_REVISION,
                "source_hashes": RAW_HASHES, "categories": 77,
                "splits": {name: {"count": len(rows), "classes": len({x[2] for x in rows}),
                                  "minimum_per_class": min(Counter(x[2] for x in rows).values())}
                           for name, rows in parts.items()},
                "normalized_text_overlap_across_splits": False,
                "teacher_inputs_sha256": digest(args.out / "teacher-inputs.jsonl")}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def config(dataset: Path) -> TeacherConfig:
    return TeacherConfig(labels=tuple(json.loads((dataset / "categories.json").read_text())),
                         task_description=TASK_DESCRIPTION,
                         annotation_version=ANNOTATION_VERSION, max_output_tokens=32,
                         repair_on_invalid=True,
                         label_aliases=(("top_up_by_card", "topping_up_by_card"),))


def plan(args) -> None:
    cfg = config(args.dataset)
    examples = read_examples(args.input or args.dataset / "teacher-inputs.jsonl")
    store = AnnotationStore(args.teacher)
    from src.teacher.deepseek import _json, _price
    missing = {cfg.key(item.text): item for item in examples if cfg.key(item.text) not in store.annotations}
    sizes = [max(len(_json(cfg.request(item.text)).encode()),
                 len(_json(cfg.repair_request(item.text, "X" * 1024)).encode()))
             for item in missing.values()]
    print(json.dumps({"unlabeled_inputs": len(examples), "new_unique_calls": len(missing),
                      "max_request_bytes": max(sizes, default=0),
                      "worst_case_peak_reserved_usd_one_attempt": sum(
                          _price(0, size + 1024, cfg.max_output_tokens) for size in sizes),
                      "teacher_cache": str(args.teacher), "existing": store.summary()}, indent=2))


def annotate(args) -> None:
    if not args.allow_paid:
        raise ValueError("live API annotation requires --allow-paid; run plan first")
    items = read_examples(args.input or args.dataset / "teacher-inputs.jsonl")
    result = run_parallel(items, args.teacher,
                          limits=BudgetLimits(args.max_calls, args.max_dollars,
                                              args.max_input_bytes, 2),
                          config=config(args.dataset), workers=args.workers)
    print(json.dumps(result, indent=2))


def pilot(args) -> None:
    if not args.allow_paid:
        raise ValueError("live API pilot requires --allow-paid; run plan first")
    inputs = read_examples(args.dataset / "development.jsonl")
    teacher = DeepSeekTeacher(args.teacher,
                              limits=BudgetLimits(args.max_calls, args.max_dollars,
                                                  args.max_input_bytes, 2),
                              config=config(args.dataset))
    answers = teacher.query(inputs)
    truth = {row["id"]: row["label"] for row in
             read_jsonl(args.dataset / "scorer" / "development.jsonl")}
    accuracy = sum(row.teacher_label == truth[row.id] for row in answers) / len(answers)
    result = {"scope": "development pilot; not held-out test", "count": len(answers),
              "accuracy": accuracy, "teacher_cache": str(args.teacher),
              "ledger_sha256": digest(args.teacher / "ledger.jsonl"),
              "cost_and_attempts": teacher.summary()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def replay(args) -> None:
    if args.seed not in (7, 19, 41):
        raise ValueError("seed must be 7, 19, or 41")
    labels = tuple(json.loads((args.dataset / "categories.json").read_text()))
    cfg = config(args.dataset)
    teacher = ReplayTeacher(args.teacher, cfg)
    warm = read_examples(args.dataset / "warmup.jsonl")
    stream = read_examples(args.dataset / f"stream-s{args.seed}.jsonl")
    if len(warm) != 385 or len(stream) != 1540:
        raise ValueError("unexpected split sizes")
    encoder_type = MiniLMEncoder if args.encoder == "minilm" else BGEEncoder
    student = FrozenLogisticStudent(CachedEncoder(encoder_type(local_files_only=True),
                                                  args.cache), labels=labels,
                                    class_weight="balanced", seed=args.seed)
    policies = {"confidence": ConfidencePolicy(154), "audit3": MixedAuditPolicy(154),
                "random": UniformRandomPolicy(154),
                "conserved_audit3": ConservedAuditBudgetPolicy(
                    154, batches=10, stream_budget=300)}
    trigger_name = getattr(args, "retrain_trigger", "all")
    if trigger_name == "audit" and args.policy not in ("audit3", "conserved_audit3"):
        raise ValueError("audit training trigger requires random-audit routing")
    trigger = {"all": None, "every": PeriodicTrainingTrigger(1),
               "audit": AuditDisagreementTrigger()}[trigger_name]
    result = run_experiment(warm + stream,
                            config=BatchConfig(f"banking77-{args.encoder}-{args.policy}-s{args.seed}",
                                               args.seed, 385, 154,
                                               60 if args.policy == "conserved_audit3" else 30,
                                               3 if args.policy in ("audit3", "conserved_audit3") else 0),
                            student_factory=lambda: student, teacher_factory=lambda: teacher,
                            policy=policies[args.policy], retrain_decider=trigger)
    truth = {row["id"]: row["label"] for row in
             read_jsonl(args.dataset / "scorer" / "warmup.jsonl") +
             read_jsonl(args.dataset / "scorer" / "stream.jsonl")}
    metrics = evaluate(result, truth)
    if args.policy == "conserved_audit3" and metrics["stream_queries"] != 300:
        raise ValueError("conserved policy must spend exactly 300 stream teacher calls")
    usage = [record.to_dict() for record in student.usage_records]
    metrics["student_deployment_compute_seconds"] = sum(
        row["deployment_compute_ms"] + row["deployment_overhead_ms"] +
        row["deployment_setup_ms"] for row in usage) / 1000
    metrics["student_compute_seconds_by_operation"] = {
        name: sum(row["deployment_compute_ms"] + row["deployment_overhead_ms"] +
                  row["deployment_setup_ms"] for row in usage if row["operation"] == name) / 1000
        for name in ("embedding", "student_train", "student_predict")}
    metrics["online_retraining_count"] = len(result.training_events) - 1
    metrics["training_trigger"] = trigger_name
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "events.json").write_text(json.dumps(result.to_dict()) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "student_usage.json").write_text(json.dumps(usage, indent=2) + "\n")
    if args.policy == "conserved_audit3":
        (args.out / "budget_trace.json").write_text(json.dumps(
            policies[args.policy].trace, indent=2) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "dataset_manifest_sha256": digest(args.dataset / "manifest.json"),
        "teacher_ledger_sha256": digest(args.teacher / "ledger.jsonl"),
        "teacher_config": {"annotation_version": ANNOTATION_VERSION, "labels": list(labels),
                           "task_description": TASK_DESCRIPTION},
        "seed": args.seed, "policy": args.policy, "encoder": args.encoder,
        "training_trigger": trigger_name,
        "warmup": 385, "stream": 1540, "batch_size": 154,
        "query_budget_cap": 60 if args.policy == "conserved_audit3" else 30,
        "stream_budget": 300,
        "score_truth_loaded_after_replay": True}, indent=2) + "\n")
    print(json.dumps({"seed": args.seed, "policy": args.policy, "encoder": args.encoder,
                      "student_accuracy": metrics["student_accuracy_before_feedback"],
                      "returned_accuracy": metrics["returned_accuracy"],
                      "teacher_calls": metrics["warmup_queries"] + metrics["stream_queries"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--raw", type=Path, default=Path("artifacts/raw/banking77"))
    prep.add_argument("--out", type=Path, default=Path("artifacts/banking77"))
    for name in ("plan", "pilot", "annotate", "replay"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dataset", type=Path, default=Path("artifacts/banking77"))
        cmd.add_argument("--teacher", type=Path, default=Path("artifacts/teacher/banking77-deepseek-v2"))
        if name != "replay":
            cmd.add_argument("--input", type=Path)
        if name in ("pilot", "annotate"):
            cmd.add_argument("--allow-paid", action="store_true")
            cmd.add_argument("--max-calls", type=int, default=2200)
            cmd.add_argument("--max-dollars", type=float, default=3.0)
            cmd.add_argument("--max-input-bytes", type=int, default=8000)
        if name == "pilot":
            cmd.add_argument("--out", type=Path, default=Path("report/banking77_deepseek_pilot.json"))
        if name == "annotate":
            cmd.add_argument("--workers", type=int, default=12)
        if name == "replay":
            cmd.add_argument("--seed", type=int, required=True)
            cmd.add_argument("--policy", choices=("confidence", "audit3", "random",
                                                  "conserved_audit3"), required=True)
            cmd.add_argument("--encoder", choices=("minilm", "bge"), default="minilm")
            cmd.add_argument("--retrain-trigger", choices=("all", "every", "audit"), default="all")
            cmd.add_argument("--cache", type=Path, default=Path("artifacts/banking77-embeddings"))
            cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "plan": plan, "pilot": pilot,
     "annotate": annotate, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
