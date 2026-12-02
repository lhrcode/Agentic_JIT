"""Run or resume the paired 3-seed, 4-policy Gemma online JIT campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config_path = args.config or args.repo / "configs" / "trec_gemma_online.json"
    config = json.loads(config_path.read_text())
    if (config.get("schema_version") != 1 or config.get("warmup_size") != 200 or
            config.get("batch_size") != 200 or config.get("stream_size") != 4000 or
            config.get("query_budget") != 40 or config.get("online_epochs_per_batch") != 1 or
            config.get("policies") != ["confidence", "audit4", "audit10", "random"] or
            config.get("order_seeds") != [7, 19, 41]):
        raise ValueError("unexpected online campaign configuration")
    seeds = tuple(config["order_seeds"])
    policies = tuple(config["policies"])
    args.out.mkdir(parents=True, exist_ok=True)
    own = Path(__file__).resolve().parent
    manifest = {"protocol": "200 warmup + 20 x (200 predictions, 40 teacher queries, 1 cumulative LoRA epoch)",
                "config_sha256": digest(config_path),
                "seeds": seeds, "policies": policies, "runs": []}
    for seed in seeds:
        first = None
        for policy in policies:
            name = f"s{seed}-{policy}"
            out = args.out / name
            metrics_path = out / "metrics.json"
            if not metrics_path.is_file():
                print(f"START {name}", flush=True)
                env = dict(os.environ, PYTHONPATH=str(args.repo.resolve()))
                with (args.out / f"{name}.log").open("w") as log:
                    subprocess.run([sys.executable, str(own / "run_gemma_online.py"),
                                    "--repo", str(args.repo), "--model-path", str(args.model_path),
                                    "--seed", str(seed), "--policy", policy, "--out", str(out)],
                                   stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            metrics = json.loads(metrics_path.read_text())
            run = json.loads((out / "events.json").read_text())
            first_batch = [(e["example_id"], e["prediction"], e["probabilities"], e["confidence"])
                           for e in run["events"] if e["batch"] == 1]
            if len(first_batch) != 200:
                raise ValueError(f"wrong first batch: {name}")
            if first is None:
                first = first_batch
            elif first_batch != first:
                raise ValueError(f"first batch differs across policies: {name}")
            if metrics["warmup_queries"] != 200 or metrics["stream_queries"] != 800:
                raise ValueError(f"teacher budget violated: {name}")
            manifest["runs"].append({"name": name, "seed": seed, "policy": policy,
                                     "events_sha256": digest(out / "events.json"),
                                     "metrics_sha256": digest(metrics_path)})
            (args.out / "campaign.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"DONE {name} student={metrics['student_accuracy_before_feedback']:.4f} "
                  f"final={metrics['returned_accuracy']:.4f} train={metrics['gemma_training_seconds_online']:.1f}s "
                  f"infer={metrics['gemma_inference_seconds']:.1f}s", flush=True)
    manifest["first_batch_predictions_equal_within_seed"] = True
    manifest["complete"] = True
    (args.out / "campaign.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
