"""Summarize a real local AI Function JIT run without publishing its raw ledger."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/ai-function-qwen3-final"))
    parser.add_argument("--ledger", type=Path,
                        default=Path("artifacts/teacher/ai-function-qwen3-final/ledger.jsonl"))
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--out", type=Path, default=Path("report/ai_function_local_smoke.json"))
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    metrics = json.loads((args.run / "metrics.json").read_text())
    events = json.loads((args.run / "events.json").read_text())
    ledger_rows = [json.loads(line) for line in args.ledger.read_text().splitlines()]
    starts = [row for row in ledger_rows if row["kind"] == "start"]
    finishes = [row for row in ledger_rows if row["kind"] == "finish"]
    queried = [row for row in events["events"] if row["teacher_label"] is not None]
    if (manifest["teacher_mode"] != "strands-ai-function-ollama" or
            manifest["teacher_config"]["provider"] != "ollama" or
            len(starts) != len(finishes) or
            {row["attempt_id"] for row in starts} != {row["attempt_id"] for row in finishes} or
            any(row["status"] != "ok" for row in finishes) or
            sorted((row["example_id"], row["teacher_label"]) for row in queried) !=
            sorted((row["id"], row["label"]) for row in finishes) or
            len(finishes) != manifest["config"]["warmup_size"] + metrics["stream_queries"] or
            digest(args.ledger) != manifest["teacher_file_sha256"]):
        raise ValueError("AI Function run and ledger do not reconcile")
    payload = {
        "schema_version": 1, "scope": "free local LLM integration smoke test, not a formal accuracy baseline",
        "model": manifest["teacher_config"]["model_id"],
        "teacher_config": manifest["teacher_config"],
        "model_manifest_sha256": (
            digest(args.model_manifest) if args.model_manifest else None),
        "ai_function_fingerprint": manifest["teacher_function_fingerprint"],
        "ledger_sha256": digest(args.ledger),
        "events_sha256": digest(args.run / "events.json"),
        "metrics_sha256": digest(args.run / "metrics.json"),
        "input_file_sha256": manifest["file_sha256"],
        "warmup_requests": manifest["config"]["warmup_size"],
        "scored_requests": len(events["events"]) - manifest["config"]["warmup_size"],
        "teacher_function_calls": len(finishes),
        "underlying_model_calls": sum(row["model_calls"] for row in finishes),
        "input_tokens": sum(row["input_tokens"] for row in finishes),
        "output_tokens": sum(row["output_tokens"] for row in finishes),
        "teacher_latency_sum_ms": sum(row["latency_ms"] for row in finishes),
        "stream_teacher_calls": metrics["stream_queries"],
        "returned_accuracy": metrics["returned_accuracy"],
        "student_accuracy_before_feedback": metrics["student_accuracy_before_feedback"],
        "api_cost_usd": metrics["physical_teacher_api_usd_this_replay"],
        "local_teacher_hardware_cost": "unpriced",
        "training_events": len(events["training_events"]),
        "note": "Teacher quality is poor on this tiny toy set; do not merge with DeepSeek replay metrics.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
