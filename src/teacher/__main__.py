"""Explicit offline annotation and network-free replay of unlabeled JSONL."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from src.contracts import Example
from .deepseek import (
    AnnotationStore, BudgetLimits, DeepSeekTeacher, ReplayTeacher,
    TeacherConfig, TeacherError, TREC_LABELS, TREC_TASK_DESCRIPTION,
    _json, _price,
)


def read_examples(path: str | Path) -> list[Example]:
    examples = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != {"id", "text"}:
                raise ValueError(f"line {number}: input must contain exactly id and text; remove evaluation labels")
            if (not isinstance(row["id"], str) or not row["id"]
                    or not isinstance(row["text"], str) or not row["text"].strip()):
                raise ValueError(f"line {number}: id and text must be nonempty strings")
            examples.append(Example(**row))
    if not examples or len({x.id for x in examples}) != len(examples):
        raise ValueError("input must have at least one example and unique IDs")
    return examples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "annotate", "replay"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--input", required=True, help="unlabeled {id,text} JSONL")
        sub.add_argument("--cache", required=True, help="persistent annotation directory")
        sub.add_argument("--labels", nargs="+", default=list(TREC_LABELS))
        sub.add_argument("--task-description", help="frozen classification instruction")
        sub.add_argument("--annotation-version", default="trec6-v1-2026-11-30")
        sub.add_argument("--max-output-tokens", type=int, default=32)
        if command == "annotate":
            sub.add_argument("--allow-paid", action="store_true", help="explicitly permit API calls")
            sub.add_argument("--max-calls", type=int, required=True, help="lifetime cap for this cache")
            sub.add_argument("--max-dollars", type=float, required=True, help="lifetime conservative model-cost cap")
            sub.add_argument("--max-input-bytes", type=int, default=24_000)
            sub.add_argument("--max-attempts", type=int, default=2)
        if command == "replay":
            sub.add_argument("--output", required=True, help="destination for queried TeacherResult JSONL")
    summary = subparsers.add_parser("summary")
    summary.add_argument("--cache", required=True)
    args = parser.parse_args(argv)
    try:
        store = AnnotationStore(args.cache)
        if args.command == "summary":
            print(json.dumps(store.summary(), indent=2))
            return 0
        labels = tuple(args.labels)
        task = args.task_description or (
            TREC_TASK_DESCRIPTION if labels == TREC_LABELS else "Classify the input into one permitted label.")
        config = TeacherConfig(labels=labels, task_description=task,
                               max_output_tokens=args.max_output_tokens,
                               annotation_version=args.annotation_version)
        examples = read_examples(args.input)
        if args.command == "plan":
            # One annotation per distinct content/request fingerprint, independent of IDs.
            missing = {config.key(x.text): x for x in examples if config.key(x.text) not in store.annotations}
            estimates = [len(_json(config.request(x.text)).encode("utf-8")) for x in missing.values()]
            print(json.dumps({"input_examples": len(examples), "new_unique_annotations": len(missing),
                              "maximum_request_bytes": max(estimates, default=0),
                              "one_attempt_each_peak_reservation_usd": sum(
                                  _price(0, size + 1024, config.max_output_tokens) for size in estimates),
                              "note": "No API calls. Retry allowance, existing spend and limits must also be budgeted.",
                              "existing_ledger": store.summary()}, indent=2))
            return 0
        if args.command == "annotate":
            if not args.allow_paid:
                raise ValueError("annotation requires --allow-paid; use the plan command without paid access")
            limits = BudgetLimits(args.max_calls, args.max_dollars, args.max_input_bytes, args.max_attempts)
            teacher = DeepSeekTeacher(args.cache, limits=limits, config=config)
            teacher.query(examples)
            print(json.dumps(teacher.summary(), indent=2))
            return 0
        output = Path(args.output)
        if output.resolve() in {Path(args.input).resolve(), store.ledger_path.resolve()}:
            raise ValueError("replay output must not overwrite the input or cache ledger")
        if output.exists():
            raise ValueError("replay output already exists; choose a new output path")
        results = ReplayTeacher(args.cache, config).query(examples)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as handle:
            for result in results:
                handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        print(json.dumps({"released": len(results), "physical_api_calls": 0,
                          "cost_scope": "recorded simulated teacher usage, not free deployment",
                          "output": str(output)}, indent=2))
        return 0
    except (TeacherError, ValueError, OSError) as exc:
        print(f"Teacher operation stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
