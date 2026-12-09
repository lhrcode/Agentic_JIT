"""Offline Banking77 sample-efficiency on the authors' disjoint test split.

The labels are from the recorded DeepSeek campaign, never test gold. Training
prefixes above 685 labels exceed the deployed online policy's teacher budget
and are explicitly an offline upper-budget diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import f1_score

from examples.banking77_jit import config, read_jsonl
from src.student import BGEEncoder, CachedEncoder, FrozenLogisticStudent, MiniLMEncoder
from src.teacher import ReplayTeacher
from src.teacher.__main__ import read_examples


def score(gold: list[str], predicted: list[str], labels: tuple[str, ...]) -> dict:
    if len(gold) != len(predicted):
        raise ValueError("score length mismatch")
    return {"accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "macro_f1": float(f1_score(gold, predicted, labels=labels, average="macro"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/banking77"))
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/teacher/banking77-deepseek-v2"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/banking77-embeddings"))
    parser.add_argument("--out", type=Path, default=Path("report/banking77_ladder.json"))
    args = parser.parse_args()
    labels = tuple(json.loads((args.dataset / "categories.json").read_text()))
    warm = read_examples(args.dataset / "warmup.jsonl")
    holdout = read_examples(args.dataset / "holdout.jsonl")
    truth = {row["id"]: row["label"] for row in
             read_jsonl(args.dataset / "scorer" / "holdout.jsonl")}
    if len(labels) != 77 or len(warm) != 385 or len(holdout) != 3079 or set(truth) != {x.id for x in holdout}:
        raise ValueError("invalid dataset")
    gold = [truth[item.id] for item in holdout]
    teacher = ReplayTeacher(args.teacher, config(args.dataset))
    runs = []
    for encoder_name, encoder_type in (("minilm", MiniLMEncoder), ("bge", BGEEncoder)):
        encoder = CachedEncoder(encoder_type(local_files_only=True), args.cache)
        for seed in (7, 19, 41):
            stream = read_examples(args.dataset / f"stream-s{seed}.jsonl")
            if len(stream) != 1540:
                raise ValueError("invalid online stream")
            ordered = warm + stream
            for count in (385, 770, 1155, 1925):
                released = teacher.query(ordered[:count])
                subset = list(zip(ordered[:count], [row.teacher_label for row in released]))
                student = FrozenLogisticStudent(encoder, labels=labels,
                                                class_weight="balanced", seed=seed)
                student.fit(subset)
                predicted = student.predict(holdout)
                result = score(gold, [row.label for row in predicted], labels)
                row = {"encoder": encoder_name, "seed": seed, "teacher_labels": count,
                       "model_version": student.model_version, "holdout": result}
                if count == 385:
                    stream_predicted = student.predict(stream)
                    stream_truth = {entry["id"]: entry["label"] for entry in
                                    read_jsonl(args.dataset / "scorer" / "stream.jsonl")}
                    row["fixed_online_stream"] = score(
                        [stream_truth[item.id] for item in stream],
                        [item.label for item in stream_predicted], labels)
                runs.append(row)
                print(f"{encoder_name} seed={seed} n={count} "
                      f"accuracy={result['accuracy']:.3f} macro_f1={result['macro_f1']:.3f}", flush=True)
    summary = []
    for encoder_name in ("minilm", "bge"):
        for count in (385, 770, 1155, 1925):
            group = [row["holdout"] for row in runs if row["encoder"] == encoder_name and
                     row["teacher_labels"] == count]
            summary.append({"encoder": encoder_name, "teacher_labels": count,
                            **{key: {"mean": mean(row[key] for row in group),
                                     "sd_across_orders": stdev(row[key] for row in group)}
                               for key in ("accuracy", "macro_f1")}})
    output = {"scope": "exploratory offline sample-efficiency on 3079 disjoint official test inputs",
              "teacher_ledger_sha256": hashlib.sha256(
                  (args.teacher / "ledger.jsonl").read_bytes()).hexdigest(),
              "gold_used_only_for_scoring": True, "candidate_selection_on_holdout": False,
              "counts_above_685_exceed_online_policy_budget": True,
              "runs": runs, "summary": summary,
              "fixed_online_stream_summary": {
                  name: {key: {"mean": mean(row["fixed_online_stream"][key] for row in runs
                                               if row["encoder"] == name and row["teacher_labels"] == 385),
                               "sd_across_orders": stdev(row["fixed_online_stream"][key] for row in runs
                                                         if row["encoder"] == name and row["teacher_labels"] == 385)}
                         for key in ("accuracy", "macro_f1")}
                  for name in ("minilm", "bge")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
