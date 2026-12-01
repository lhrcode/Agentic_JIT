"""Connect an annotated TREC stream to the equal-budget experiment runner."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from src.data.trec import LABELS, read_inputs
from src.evaluation import evaluate
from src.policies import AdaptiveAuditPolicy, ConfidencePolicy, MixedAuditPolicy, UniformRandomPolicy
from src.runner import BatchConfig, run_experiment
from src.student import CachedEncoder, FrozenLogisticStudent, HashingEncoder, MiniLMEncoder
from src.teacher import ReplayTeacher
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
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--encoder", choices=["minilm", "hashing"], default="minilm")
    p.add_argument("--embedding-cache", type=Path, default=Path("artifacts/embeddings"))
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--policy", choices=["confidence", "mixed", "random", "adaptive"], default="confidence")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--query-budget", type=int, default=40)
    p.add_argument("--audits", type=int, default=0)
    p.add_argument("--compute-usd-per-hour", type=float, default=0.0)
    args = p.parse_args()
    warm = read_inputs(args.dataset / "warmup.jsonl")
    stream = read_inputs(args.dataset / "stream.jsonl")

    def truth():
        return {r["id"]: r["label"] for r in read_records(args.dataset / "scorer" / "truth.jsonl")}

    def teacher():
        if args.deepseek_cache is not None:
            return ReplayTeacher(args.deepseek_cache)
        return RecordedTeacher(read_records(args.local_annotations))

    def encoder():
        options = {"compute_cost_per_hour": args.compute_usd_per_hour}
        base = (MiniLMEncoder(local_files_only=args.local_files_only, **options)
                if args.encoder == "minilm" else HashingEncoder(**options))
        return CachedEncoder(base, args.embedding_cache)

    args.out.mkdir(parents=True, exist_ok=True)
    policies = {"confidence": ConfidencePolicy, "mixed": MixedAuditPolicy,
                "random": UniformRandomPolicy, "adaptive": AdaptiveAuditPolicy}
    model = FrozenLogisticStudent(encoder(), labels=LABELS, seed=args.seed,
                                  compute_cost_per_hour=args.compute_usd_per_hour)
    config = BatchConfig(f"{args.policy}-s{args.seed}-a{args.audits}", args.seed, len(warm),
                         args.batch_size, args.query_budget, args.audits)
    run = run_experiment(warm + stream, config=config, student_factory=lambda: model,
                         teacher_factory=teacher, policy=policies[args.policy](args.batch_size))
    metrics = evaluate(run, truth())
    metrics["physical_student_compute_usd"] = sum(r.cost for r in model.usage_records)
    metrics["physical_teacher_api_usd_this_replay"] = 0.0
    metrics["student_component_deployment_cost_usd"] = sum(r.deployment_cost for r in model.usage_records)
    metrics["deployment_total_usd"] = (metrics["teacher_cost_including_warmup"]
                                       + metrics["student_component_deployment_cost_usd"])
    metrics["cost_scope"] = "teacher plus embedding, fit and predict at the configured local compute rate"
    write_json(args.out / "events.json", run.to_dict())
    write_json(args.out / "usage.json", [asdict(r) for r in model.usage_records])
    write_json(args.out / "metrics.json", metrics)
    teacher_file = (args.deepseek_cache / "ledger.jsonl"
                    if args.deepseek_cache is not None else args.local_annotations)
    write_json(args.out / "manifest.json", {
        "policy": args.policy, "config": asdict(config), "encoder": args.encoder,
        "encoder_fingerprint": model.encoder.fingerprint, "compute_usd_per_hour": args.compute_usd_per_hour,
        "teacher_mode": "deepseek-replay" if args.deepseek_cache is not None else "recorded-labels",
        "teacher_file_sha256": digest(teacher_file),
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
