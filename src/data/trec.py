"""Build deterministic online and development streams from the original TREC questions."""

import argparse
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from src.contracts import Example

URL = "https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label"
DIGEST = "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3"
LABELS = ("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM")
SPLIT_SEED = 269


@dataclass(frozen=True)
class Row:
    example: Example
    label: str


def load_rows(path: Path) -> list[Row]:
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("TREC train file differs from the pinned source")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    rows = []
    for index, line in enumerate(raw.decode("latin-1").splitlines(), start=1):
        category, question = line.split(" ", 1)
        label = category.split(":", 1)[0]
        if label not in LABELS or not question.strip():
            raise ValueError(f"invalid original row {index}")
        rows.append(Row(Example(f"trec-train-{index:04d}", question.strip()), label))
    return rows


def partition(rows, sizes, seed):
    """Assign equal normalized question texts together, while keeping exact split sizes."""
    groups = defaultdict(list)
    for row in rows:
        groups[" ".join(row.example.text.casefold().split())].append(row)
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    parts = {}
    for name, size in sizes.items():
        selected, remaining = [], []
        for key in keys:
            group = groups[key]
            if len(group) <= size - len(selected):
                selected.extend(group)
            else:
                remaining.append(key)
        if len(selected) != size:
            raise ValueError(f"insufficient independent questions for split {name}")
        rng.shuffle(selected)
        parts[name] = selected
        keys = remaining
    return parts


def dump_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_inputs(path):
    with Path(path).open(encoding="utf-8") as source:
        return [Example(**json.loads(line)) for line in source if line.strip()]


def prepare(raw, output, profile="full", order_seed=7):
    if profile not in {"full", "pilot"}:
        raise ValueError("profile must be full or pilot")
    parts = partition(load_rows(raw), {"development": 200, "calibration": 100,
                                      "warmup": 200, "stream": 4000}, SPLIT_SEED)
    if profile == "pilot":
        parts = partition(parts["development"], {"warmup": 24, "stream": 48}, SPLIT_SEED + 1)
    random.Random(order_seed).shuffle(parts["stream"])
    output.mkdir(parents=True, exist_ok=True)
    scorer = output / "scorer"
    scorer.mkdir(exist_ok=True)
    for name, rows in parts.items():
        dump_jsonl(output / f"{name}.jsonl", (asdict(row.example) for row in rows))
        dump_jsonl(scorer / f"{name}.jsonl", ({"id": row.example.id, "label": row.label} for row in rows))
    run = parts["warmup"] + parts["stream"]
    dump_jsonl(output / "inputs.jsonl", (asdict(row.example) for row in run))
    dump_jsonl(scorer / "truth.jsonl", ({"id": row.example.id, "label": row.label} for row in run))
    files = [output / "inputs.jsonl", scorer / "truth.jsonl"]
    for name in parts:
        files.extend([output / f"{name}.jsonl", scorer / f"{name}.jsonl"])
    manifest = {"source": URL, "sha256": DIGEST, "profile": profile, "split_seed": SPLIT_SEED,
                "order_seed": order_seed, "labels": LABELS,
                "counts": {name: len(rows) for name, rows in parts.items()},
                "files_sha256": {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in files}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("artifacts/raw/train_5500.label"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["full", "pilot"], default="full")
    parser.add_argument("--order-seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw, args.output, args.profile, args.order_seed), indent=2))
