"""Run the frozen, paired B campaign from a local DeepSeek replay ledger.

This command cannot call a teacher API. It invokes runtime_replay with a fresh
student and ReplayTeacher for every policy/seed, then checks exact budgets and
first-batch equality before writing a campaign manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(args: list[str], log: Path | None = None) -> None:
    if log is None:
        subprocess.run(args, check=True)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as output:
            subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, check=True)


def validate_run(path: Path, *, seed: int, policy: dict, config: dict,
                 teacher_sha: str, dataset: Path) -> dict:
    if any(not (path / name).is_file() for name in
           ("manifest.json", "metrics.json", "events.json", "usage.json", "student.json")):
        raise ValueError(f"incomplete run output: {path}")
    manifest, metrics, result = (read(path / name) for name in
                                 ("manifest.json", "metrics.json", "events.json"))
    expected = config["stream_size"] // config["batch_size"]
    if (manifest["teacher_file_sha256"] != teacher_sha or
            manifest["encoder"] != config["encoder"] or
            manifest["compute_usd_per_hour"] != config["compute_usd_per_hour"] or
            manifest["file_sha256"]["stream.jsonl"] != digest(dataset / "stream.jsonl") or
            manifest["config"]["seed"] != seed or
            manifest["policy"] != policy["name"] or
            manifest["config"]["audit_count"] != policy["audits"] or
            manifest["config"]["batch_size"] != config["batch_size"] or
            manifest["config"]["query_budget"] != config["query_budget"] or
            metrics["warmup_queries"] != config["warmup_size"] or
            metrics["stream_queries"] != expected * config["query_budget"] or
            len(result["training_events"]) != expected + 1):
        raise ValueError(f"run did not match the frozen campaign: {path}")
    first = tuple((e["example_id"], e["prediction"], e["probabilities"],
                   e["confidence"], e["model_version"])
                  for e in result["events"] if e["batch"] == 1)
    if len(first) != config["batch_size"]:
        raise ValueError(f"incomplete first batch: {path}")
    return {"first_batch": first, "accuracy": metrics["student_accuracy_before_feedback"],
            "manifest_sha256": digest(path / "manifest.json"),
            "events_sha256": digest(path / "events.json"),
            "metrics_sha256": digest(path / "metrics.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/trec_deepseek_b.json"))
    parser.add_argument("--raw", type=Path, default=Path("artifacts/raw/train_5500.label"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--results", type=Path, default=Path("results/b-campaign"))
    parser.add_argument("--resume", action="store_true", help="reuse only validated completed runs")
    args = parser.parse_args()
    config = read(args.config)
    if (config["schema_version"] != 1 or config["encoder"] != "minilm" or
            config["stream_size"] % config["batch_size"] or
            len(set(config["order_seeds"])) != len(config["order_seeds"])):
        raise ValueError("invalid frozen campaign configuration")
    teacher_sha = digest(args.teacher_cache / "ledger.jsonl")
    args.results.mkdir(parents=True, exist_ok=True)
    run_entries = []
    for seed in config["order_seeds"]:
        dataset = args.artifacts / f"trec-s{seed}"
        run([sys.executable, "-m", "src.data.trec", "--raw", str(args.raw),
             "--output", str(dataset), "--order-seed", str(seed)],
            args.results / f"trec-s{seed}.log")
        dataset_manifest = read(dataset / "manifest.json")
        if (dataset_manifest["counts"]["warmup"] != config["warmup_size"] or
                dataset_manifest["counts"]["stream"] != config["stream_size"]):
            raise ValueError("dataset sizes do not match the frozen campaign")
        first_batches = []
        for policy in config["policies"]:
            name = f"s{seed}-{policy['name']}-a{policy['audits']}"
            target = args.results / name
            if not args.resume or not (target / "metrics.json").exists():
                run([sys.executable, "-m", "examples.runtime_replay",
                     "--dataset", str(dataset), "--deepseek-cache", str(args.teacher_cache),
                     "--encoder", config["encoder"], "--local-files-only",
                     "--embedding-cache", str(args.artifacts / "embeddings"),
                     "--seed", str(seed), "--policy", policy["name"],
                     "--audits", str(policy["audits"]),
                     "--batch-size", str(config["batch_size"]),
                     "--query-budget", str(config["query_budget"]),
                     "--compute-usd-per-hour", str(config["compute_usd_per_hour"]),
                     "--out", str(target)], target / "run.log")
            validated = validate_run(target, seed=seed, policy=policy, config=config,
                                     teacher_sha=teacher_sha, dataset=dataset)
            first_batches.append(validated.pop("first_batch"))
            run_entries.append({"seed": seed, "policy": policy, "directory": name,
                                "dataset_manifest_sha256": digest(dataset / "manifest.json"),
                                **validated})
            print(f"{name}: pre-feedback accuracy {validated['accuracy']:.4f}", flush=True)
        if any(batch != first_batches[0] for batch in first_batches[1:]):
            raise ValueError(f"seed {seed}: first-batch predictions differ across policies")
    packages = {name: version(name) for name in
                ("numpy", "scipy", "scikit-learn", "torch", "transformers",
                 "huggingface-hub", "matplotlib")}
    campaign = {"config": config, "config_sha256": digest(args.config),
                "teacher_ledger_sha256": teacher_sha, "python": sys.version.split()[0],
                "packages": packages, "platform": platform.platform(),
                "machine": platform.machine(), "runs": run_entries,
                "first_batch_predictions_equal_within_seed": True,
                "physical_teacher_api_calls_during_replay": 0}
    (args.results / "campaign.json").write_text(
        json.dumps(campaign, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
