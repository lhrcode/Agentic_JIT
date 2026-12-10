"""Create a text-disjoint TREC holdout from original rows never used by JIT.

This is a fixed post-stream check of saved students, not a new online replay.
The original source digest and partition function are enforced by src.data.trec.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.data.trec import SPLIT_SEED, load_rows, partition


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    raw = repo / "artifacts/raw/train_5500.label"
    rows = load_rows(raw)
    parts = partition(rows, {"development": 200, "calibration": 100,
                             "warmup": 200, "stream": 4000}, SPLIT_SEED)
    used = {row.example.id for group in parts.values() for row in group}
    used_text = {" ".join(row.example.text.casefold().split())
                 for group in parts.values() for row in group}
    holdout = [row for row in rows if row.example.id not in used]
    if len(holdout) != 952 or any(" ".join(row.example.text.casefold().split())
                                  in used_text for row in holdout):
        raise ValueError("holdout overlaps a prior JIT partition")
    out.mkdir(parents=True, exist_ok=True)
    inputs, truth = out / "inputs.jsonl", out / "truth.jsonl"
    inputs.write_text("".join(json.dumps({"id": row.example.id,
                                           "text": row.example.text}, ensure_ascii=False) + "\n"
                              for row in holdout))
    truth.write_text("".join(json.dumps({"id": row.example.id,
                                          "label": row.label}) + "\n"
                             for row in holdout))
    manifest = {"scope": "unused original TREC train rows; post-stream holdout",
                "rows": len(holdout), "unique_texts": len({row.example.text for row in holdout}),
                "original_sha256": digest(raw), "inputs_sha256": digest(inputs),
                "truth_sha256": digest(truth), "partition_seed": SPLIT_SEED,
                "score_policy": "fixed final student; query lowest-confidence 20% per 200-row batch; no holdout labels used to train"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
