"""Connect an annotated TREC stream to the equal-budget experiment runner."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from src.data.trec import LABELS, read_inputs
from src.evaluation import evaluate
from src.policies import (AdaptiveAuditPolicy, ConfidencePolicy, MixedAuditPolicy,
                          ThresholdCapPolicy, UniformRandomPolicy)
from src.runner import BatchConfig, run_experiment
from src.student import (BGEEncoder, CachedEncoder, FrozenLogisticStudent, HashingEncoder,
                         MiniLMEncoder, ValidationSelectedStudent)
from src.teacher import AIFunctionConfig, AIFunctionTeacher, ReplayTeacher, TeacherError
from src.teacher.recorded import RecordedTeacher


def read_records(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    teacher_source = p.add_mutually_exclusive_group(required=True)
    teacher_source.add_argument("--deepseek-cache", type=Path)
    teacher_source.add_argument("--local-annotations", type=Path)
    teacher_source.add_argument("--ai-function-ledger", type=Path,
                                help="live Strands @ai_function teacher; uses a separate ledger")
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--ai-function-provider", choices=["deepseek", "ollama"], default="deepseek")
    p.add_argument("--ai-function-model", help="required for local Ollama, e.g. qwen3:0.6b")
    p.add_argument("--ai-function-max-output-tokens", type=int, default=64)
    p.add_argument("--ai-function-max-attempts", type=int, default=0)
    p.add_argument("--max-teacher-function-calls", type=int)
    p.add_argument("--max-teacher-estimated-usd", type=float)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder", choices=["minilm", "bge", "hashing"], default="minilm")
    p.add_argument("--student-class-weight", choices=["none", "balanced", "auto"], default="none",
                   help="auto selects plain or balanced LR after each fit using independent teacher validation")
    p.add_argument("--auto-bge", action="store_true",
                   help="add frozen BGE-small plus LR as an automatic student candidate")
    p.add_argument("--auto-validation-inputs", type=Path,
                   help="independent input-only development split; required with a live AI Function teacher")
    p.add_argument("--embedding-cache", type=Path, default=Path("artifacts/embeddings"))
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--policy", choices=["confidence", "threshold_cap", "mixed", "random", "adaptive"], default="confidence")
    p.add_argument("--confidence-threshold", type=float, default=0.95,
                   help="for threshold_cap: query below this confidence, up to query-budget per batch")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--query-budget", type=int, default=40)
    p.add_argument("--audits", type=int, default=0)
    p.add_argument("--compute-usd-per-hour", type=float, default=0.0)
    args = p.parse_args()
    if args.ai_function_ledger is not None:
        if args.max_teacher_function_calls is None or args.max_teacher_estimated_usd is None:
            p.error("AI Function requires --max-teacher-function-calls and --max-teacher-estimated-usd")
        if args.ai_function_provider == "deepseek" and not args.allow_paid:
            p.error("DeepSeek AI Function requires --allow-paid")
        if args.ai_function_provider == "ollama" and not args.ai_function_model:
            p.error("local Ollama AI Function requires --ai-function-model")
    if args.student_class_weight == "auto" and args.deepseek_cache is None and args.ai_function_ledger is None:
        p.error("auto selection requires a DeepSeek replay or live AI Function teacher")
    if args.student_class_weight == "auto" and args.ai_function_ledger is not None and args.auto_validation_inputs is None:
        p.error("live AI Function auto selection requires --auto-validation-inputs")
    if args.auto_validation_inputs is not None and args.student_class_weight != "auto":
        p.error("--auto-validation-inputs requires --student-class-weight auto")
    if args.auto_bge and (args.student_class_weight != "auto" or args.encoder != "minilm"):
        p.error("--auto-bge requires --student-class-weight auto and --encoder minilm")
    warm = read_inputs(args.dataset / "warmup.jsonl")
    stream = read_inputs(args.dataset / "stream.jsonl")

    def truth():
        return {r["id"]: r["label"] for r in read_records(args.dataset / "scorer" / "truth.jsonl")}

    def teacher():
        if args.deepseek_cache is not None:
            return ReplayTeacher(args.deepseek_cache)
        if args.ai_function_ledger is not None:
            return AIFunctionTeacher(args.ai_function_ledger, config=AIFunctionConfig(
                provider=args.ai_function_provider,
                model_id=(args.ai_function_model if args.ai_function_provider == "ollama" else "deepseek-flash"),
                base_url=("http://127.0.0.1:11434" if args.ai_function_provider == "ollama"
                          else "https://api.deepseek.com"),
                max_output_tokens=args.ai_function_max_output_tokens,
                max_attempts=args.ai_function_max_attempts,
                max_function_calls=args.max_teacher_function_calls,
                max_estimated_usd=args.max_teacher_estimated_usd))
        return RecordedTeacher(read_records(args.local_annotations))

    def encoder():
        options = {"compute_cost_per_hour": args.compute_usd_per_hour}
        base = (MiniLMEncoder(local_files_only=args.local_files_only, **options)
                if args.encoder == "minilm" else
                BGEEncoder(local_files_only=args.local_files_only, **options)
                if args.encoder == "bge" else HashingEncoder(**options))
        return CachedEncoder(base, args.embedding_cache)

    args.out.mkdir(parents=True, exist_ok=True)
    policies = {"confidence": ConfidencePolicy, "threshold_cap": ThresholdCapPolicy,
                "mixed": MixedAuditPolicy, "random": UniformRandomPolicy,
                "adaptive": AdaptiveAuditPolicy}
    validation = []
    validation_cost = 0.0
    validation_path = args.auto_validation_inputs or args.dataset / "development.jsonl"
    teacher_instance = teacher()
    if args.student_class_weight == "auto":
        validation_inputs = read_inputs(validation_path)
        if (len(validation_inputs) < 2 or
                {item.id for item in validation_inputs} & {item.id for item in warm + stream} or
                {" ".join(item.text.casefold().split()) for item in validation_inputs} &
                {" ".join(item.text.casefold().split()) for item in warm + stream}):
            raise ValueError("student validation is too small or overlaps warmup/scoring inputs")
        if args.ai_function_ledger is not None:
            released = teacher_instance.query(validation_inputs)
            if len(released) != len(validation_inputs) or [row.id for row in released] != [item.id for item in validation_inputs]:
                raise ValueError("AI Function validation labels do not match requested inputs")
            validation = list(zip(validation_inputs, (row.teacher_label for row in released)))
            validation_cost = sum(row.cost for row in released)
        else:
            for example in validation_inputs:
                try:
                    result = teacher_instance.query([example])[0]
                    validation.append((example, result.teacher_label))
                    validation_cost += result.cost
                except TeacherError as exc:
                    if not str(exc).startswith("No matching annotation"):
                        raise
            if args.auto_validation_inputs is None and len(validation) != 72:
                raise ValueError("auto selection expects 72 independent DeepSeek development labels")
        if len(validation) < 2:
            raise ValueError("auto selection needs at least two released development labels")
    model = (ValidationSelectedStudent(encoder(), validation, labels=LABELS, seed=args.seed,
                                       compute_cost_per_hour=args.compute_usd_per_hour,
                                       bge_encoder=(CachedEncoder(
                                           BGEEncoder(local_files_only=args.local_files_only,
                                                      compute_cost_per_hour=args.compute_usd_per_hour),
                                           args.embedding_cache) if args.auto_bge else None))
             if args.student_class_weight == "auto" else
             FrozenLogisticStudent(encoder(), labels=LABELS, seed=args.seed,
                                   class_weight=(None if args.student_class_weight == "none" else "balanced"),
                                   compute_cost_per_hour=args.compute_usd_per_hour))
    config = BatchConfig(f"{args.policy}-s{args.seed}-a{args.audits}", args.seed, len(warm),
                         args.batch_size, args.query_budget, args.audits)
    run = run_experiment(warm + stream, config=config, student_factory=lambda: model,
                         teacher_factory=lambda: teacher_instance,
                         policy=(ThresholdCapPolicy(args.batch_size, threshold=args.confidence_threshold)
                                 if args.policy == "threshold_cap" else
                                 policies[args.policy](args.batch_size)))
    metrics = evaluate(run, truth())
    metrics["physical_student_compute_usd"] = sum(r.cost for r in model.usage_records)
    metrics["physical_teacher_api_usd_this_replay"] = sum(
        record.get("cost_usd") or 0 for record in getattr(teacher_instance, "usage_records", ())
        if record.get("kind") == "finish") if args.ai_function_ledger is not None else 0.0
    metrics["student_component_deployment_cost_usd"] = sum(r.deployment_cost for r in model.usage_records)
    metrics["deployment_total_usd"] = (metrics["teacher_cost_including_warmup"]
                                       + metrics["student_component_deployment_cost_usd"])
    if args.student_class_weight == "auto":
        metrics["selection_validation_teacher_calls"] = len(validation)
        metrics["selection_validation_teacher_usd"] = validation_cost
        metrics["deployment_total_usd_including_validation"] = metrics["deployment_total_usd"] + validation_cost
    metrics["cost_scope"] = ("local Ollama teacher hardware is unpriced; student compute only uses the configured rate"
                             if args.ai_function_ledger is not None and args.ai_function_provider == "ollama"
                             else "teacher plus embedding, fit and predict at the configured local compute rate")
    write_json(args.out / "events.json", run.to_dict())
    write_json(args.out / "usage.json", [asdict(r) for r in model.usage_records])
    write_json(args.out / "metrics.json", metrics)
    if args.student_class_weight == "auto":
        write_json(args.out / "auto_selection.json", model.selection_trace)
    teacher_file = (args.deepseek_cache / "ledger.jsonl" if args.deepseek_cache is not None else
                    args.ai_function_ledger / "ledger.jsonl" if args.ai_function_ledger is not None else
                    args.local_annotations)
    teacher_mode = ("deepseek-replay" if args.deepseek_cache is not None else
                    f"strands-ai-function-{args.ai_function_provider}" if args.ai_function_ledger is not None
                    else "recorded-labels")
    write_json(args.out / "manifest.json", {
        "policy": args.policy, "config": asdict(config), "encoder": args.encoder,
        "confidence_threshold": args.confidence_threshold if args.policy == "threshold_cap" else None,
        "student_class_weight": args.student_class_weight,
        "auto_bge": args.auto_bge,
        "candidate_encoder_fingerprints": (model.encoder_fingerprints
                                           if args.student_class_weight == "auto" else None),
        "validation_file_sha256": digest(validation_path) if validation else None,
        "validation_teacher_labels": len(validation),
        "encoder_fingerprint": model.encoder.fingerprint, "compute_usd_per_hour": args.compute_usd_per_hour,
        "teacher_mode": teacher_mode,
        "teacher_config": (asdict(teacher_instance.config)
                           if args.ai_function_ledger is not None else None),
        "teacher_file_sha256": digest(teacher_file),
        "teacher_function_fingerprint": (teacher_instance.config.fingerprint
                                         if args.ai_function_ledger is not None else None),
        "file_sha256": {name: digest(args.dataset / name)
                        for name in ("warmup.jsonl", "stream.jsonl", "scorer/truth.jsonl")},
        "student_final_version": model.model_version,
        "original_annotation_spend": "see the physical annotation ledger or the local model manifest",
    })
    model.save(args.out / "student.json")
    print(f"{config.run_id}: {metrics['stream_queries']} queries, "
          f"pre-feedback accuracy {metrics['student_accuracy_before_feedback']:.3f}, "
          f"returned accuracy {metrics['returned_accuracy']:.3f}")


if __name__ == "__main__":
    main()
