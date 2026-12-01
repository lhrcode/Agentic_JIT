"""Run baseline smoke fixtures or score a user-supplied request stream."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from src.contracts import Example
from src.teacher.recorded import RecordedTeacher
from .core import METHODS, break_even, run_baseline, score_run
from .decider import DECIDER_MODEL_ID, DECIDER_REVISION, StrandsDecider, TREC_CRITERIA


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def read_examples(path: str | Path) -> list[Example]:
    rows = read_jsonl(path)
    if any(set(row) != {"id", "text"} for row in rows):
        raise ValueError("input files must contain id/text only; keep labels in separate files")
    return [Example(**row) for row in rows]



def fixture():
    """Small hand-written logic fixture; it is not a measured research dataset."""
    warmup_rows = [
        ("What does CPU stand for?", "ABBR"), ("What is an atom?", "DESC"),
        ("What animal has a trunk?", "ENTY"), ("Who wrote Hamlet?", "HUM"),
        ("Where is Paris?", "LOC"), ("How many minutes are in an hour?", "NUM"),
        ("What does NASA mean?", "ABBR"), ("Why does rain fall?", "DESC"),
        ("What food is made from milk?", "ENTY"), ("Who painted the Mona Lisa?", "HUM"),
        ("Where is Tokyo?", "LOC"), ("How many days are in a week?", "NUM"),
    ]
    stream_rows = [
        ("What does CPU stand for?", "ABBR"), ("Who wrote Hamlet?", "HUM"),
        ("Where is Paris?", "LOC"), ("How many minutes are in an hour?", "NUM"),
        ("What does HTML stand for?", "ABBR"), ("Why does ice float?", "DESC"),
        ("Which animal makes honey?", "ENTY"), ("Who wrote Macbeth?", "HUM"),
        ("Where is Berlin?", "LOC"), ("How many legs does a spider have?", "NUM"),
        ("Where is Berlin?", "LOC"), ("Why does ice float?", "DESC"),
    ]
    warmup = [Example(f"w{i}", text) for i, (text, _) in enumerate(warmup_rows)]
    stream = [Example(f"s{i}", text) for i, (text, _) in enumerate(stream_rows)]
    rows = warmup_rows + stream_rows
    examples = warmup + stream
    records = [{"id": example.id, "text": example.text, "teacher_label": label,
                "input_tokens": len(example.text.split()), "output_tokens": 1,
                "cost": 0.001, "latency_ms": 5.0}
               for example, (_, label) in zip(examples, rows)]
    truth = {example.id: label for example, (_, label) in zip(examples, rows)}
    return warmup, stream, records, truth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true", help="small API-free synthetic smoke test")
    parser.add_argument("--warmup")
    parser.add_argument("--stream")
    parser.add_argument("--truth", help="scorer-only JSONL {id,label}; never passed to runtime")
    teacher_group = parser.add_mutually_exclusive_group()
    teacher_group.add_argument("--teacher-cache", help="DeepSeek annotation ledger directory")
    teacher_group.add_argument("--teacher-records", help="JSONL with id, teacher_label and text or text_sha256")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:-1]))
    parser.add_argument("--encoder", choices=("hashing", "minilm"), default="minilm")
    parser.add_argument("--embedding-cache", default="artifacts/baseline-embeddings")
    parser.add_argument("--offline", action="store_true", help="load MiniLM only from local model cache")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--semantic-threshold", type=float, default=0.9)
    parser.add_argument("--retrain-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compute-cost-per-hour", type=float, default=0.0,
                        help="explicit compute valuation; 0 means unpriced compute, not free compute")
    parser.add_argument("--decider-model", default=DECIDER_MODEL_ID)
    parser.add_argument("--decider-revision", default=DECIDER_REVISION)
    parser.add_argument("--decider-device", default="cpu")
    parser.add_argument("--output", default="artifacts/baselines/results.json")
    args = parser.parse_args(argv)
    if args.fixture and any((args.warmup, args.stream, args.truth, args.teacher_cache, args.teacher_records)):
        parser.error("--fixture cannot be mixed with external input files")
    if args.fixture:
        warmup, stream, records, truth = fixture()
    else:
        if not args.warmup or not args.stream:
            parser.error("provide --fixture or both --warmup and --stream")
        warmup, stream = read_examples(args.warmup), read_examples(args.stream)
        records = read_jsonl(args.teacher_records) if args.teacher_records else None
        truth_rows = read_jsonl(args.truth) if args.truth else []
        if len({row["id"] for row in truth_rows}) != len(truth_rows):
            parser.error("duplicate evaluation label IDs")
        truth = {row["id"]: row["label"] for row in truth_rows} if args.truth else None
        if any(method != "decider" for method in args.methods) and not args.teacher_cache and records is None:
            parser.error("teacher-dependent methods need --teacher-cache or --teacher-records")

    runs = []
    summaries = []
    for method in args.methods:
        teacher = None
        if method != "decider":
            if args.teacher_cache:
                from src.teacher import ReplayTeacher
                teacher = ReplayTeacher(args.teacher_cache)
            else:
                teacher = RecordedTeacher(records)
        student = encoder = decider = None
        if method in {"semantic_cache", "fixed_student", "threshold_cascade"}:
            from src.student import HashingEncoder, MiniLMEncoder, CachedEncoder, FrozenLogisticStudent
            base = (HashingEncoder(compute_cost_per_hour=args.compute_cost_per_hour)
                    if args.fixture or args.encoder == "hashing" else
                    MiniLMEncoder(local_files_only=args.offline, compute_cost_per_hour=args.compute_cost_per_hour))
            encoder = CachedEncoder(base, args.embedding_cache)
            if method in {"fixed_student", "threshold_cascade"}:
                student = FrozenLogisticStudent(encoder, labels=tuple(TREC_CRITERIA), seed=args.seed,
                                                compute_cost_per_hour=args.compute_cost_per_hour)
        if method == "decider":
            decider = StrandsDecider(args.decider_model, revision=args.decider_revision,
                                     device=args.decider_device, compute_cost_per_hour=args.compute_cost_per_hour)
        run = run_baseline(method, warmup=warmup, stream=stream, labels=tuple(TREC_CRITERIA),
                           teacher=teacher, student=student, encoder=encoder, decider=decider,
                           threshold=args.threshold, semantic_threshold=args.semantic_threshold,
                           retrain_every=args.retrain_every, hourly_compute_cost=args.compute_cost_per_hour)
        run.metadata["fixture_only"] = args.fixture
        run.metadata["encoder_kind"] = "hashing_fixture" if args.fixture else args.encoder
        runs.append(run)
        summaries.append(score_run(run, truth) if truth is not None else {"method": method, "scored": False})
    reference = next((run for run in runs if run.method == "always_teacher"), None)
    if reference is not None:
        for run, summary in zip(runs, summaries):
            summary["break_even"] = break_even(run, reference)
    files = {name: {"path": value, "sha256": hashlib.sha256(Path(value).read_bytes()).hexdigest()}
             for name, value in (("warmup", args.warmup), ("stream", args.stream),
                                 ("truth", args.truth), ("teacher_records", args.teacher_records)) if value}
    payload = {"schema_version": 1, "fixture_only": args.fixture, "input_files": files,
               "compute_priced": args.compute_cost_per_hour > 0,
               "settings": vars(args), "summaries": summaries,
               "runs": [run.to_dict() for run in runs]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output": str(output), "summaries": summaries}, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
