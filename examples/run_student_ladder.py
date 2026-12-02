"""Compare frozen heads and a small LoRA student at matched teacher-label counts.

All candidates use exactly the same released DeepSeek labels at each checkpoint.
Independent, previously collected teacher labels select a candidate automatically.
Gold calibration labels and the official TREC test are used only for evaluation.
This is a separate fixed-heldout study, not a rerun of the online B policy loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data.trec import LABELS, read_inputs
from src.student import MiniLMEncoder
from src.teacher import ReplayTeacher
from src.teacher.deepseek import TeacherError


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def truth(path: Path) -> dict[str, str]:
    return {row["id"]: row["label"] for row in
            (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


def official_test(path: Path, expected_sha: str) -> tuple[list[str], list[str]]:
    if sha256(path) != expected_sha:
        raise ValueError("official TREC test SHA-256 differs from the frozen config")
    rows = [line.split(" ", 1) for line in path.read_text(encoding="latin-1").splitlines()]
    labels = [category.split(":", 1)[0] for category, _ in rows]
    texts = [text.strip() for _, text in rows]
    if len(rows) != 500 or any(label not in LABELS or not text for label, text in zip(labels, texts)):
        raise ValueError("invalid official TREC test file")
    return texts, labels


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def scores(expected: list[str], predicted: list[str], clean_mask: list[bool] | None = None) -> dict:
    result = {"accuracy": float(accuracy_score(expected, predicted)),
              "macro_f1": float(f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0)),
              "abbreviation_accuracy": (sum(p == "ABBR" for p, y in zip(predicted, expected) if y == "ABBR") /
                                         max(1, sum(y == "ABBR" for y in expected)))}
    if clean_mask is not None:
        clean_expected = [y for y, keep in zip(expected, clean_mask) if keep]
        clean_predicted = [p for p, keep in zip(predicted, clean_mask) if keep]
        result["no_train_text_overlap_accuracy"] = float(accuracy_score(clean_expected, clean_predicted))
    return result


def frozen_features(model: str, texts: list[str], config: dict) -> np.ndarray:
    if model == "minilm":
        encoder = MiniLMEncoder(revision=config["minilm_revision"], batch_size=32,
                                max_length=config["max_length"], local_files_only=True)
        return encoder.encode(texts)
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer
    common = dict(revision=config["bge_revision"], local_files_only=True,
                  trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(config["bge_model"], **common)
    backbone = AutoModel.from_pretrained(config["bge_model"], use_safetensors=True, **common)
    backbone.eval()
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(texts), 32):
            batch = tokenizer(texts[offset:offset + 32], padding=True, truncation=True,
                              max_length=config["max_length"], return_tensors="pt")
            hidden = backbone(**batch).last_hidden_state
            vectors.append(functional.normalize(hidden[:, 0], p=2, dim=1).numpy())
    return np.concatenate(vectors)


def frozen_run(name: str, vectors: np.ndarray, labels: list[str], size: int,
               teacher_validation: tuple[np.ndarray, list[str]],
               calibration: tuple[np.ndarray, list[str]], test: tuple[np.ndarray, list[str]],
               clean_mask: list[bool], seed: int) -> dict:
    balanced = name == "minilm_lr_balanced"
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-5,
                               random_state=seed, class_weight="balanced" if balanced else None)
    start = perf_counter()
    model.fit(vectors[:size], labels[:size])
    if not np.all(np.isfinite(model.coef_)) or not np.all(np.isfinite(model.intercept_)):
        raise ValueError(f"non-finite logistic-regression parameters: {name}, n={size}, seed={seed}")
    train_seconds = perf_counter() - start
    teacher_pred = list(model.predict(teacher_validation[0]))
    cal_pred = list(model.predict(calibration[0]))
    start = perf_counter()
    test_pred = list(model.predict(test[0]))
    inference_seconds = perf_counter() - start
    return {"name": name, "seed": seed, "training_size": size,
            "trainable_parameters": int(len(model.classes_) * (vectors.shape[1] + 1)),
            "train_wall_seconds": train_seconds,
            "test_inference_wall_seconds": inference_seconds,
            "teacher_validation": scores(teacher_validation[1], teacher_pred),
            "calibration": scores(calibration[1], cal_pred),
            "test": scores(test[1], test_pred, clean_mask)}


def lora_run(texts: list[str], labels: list[str], size: int,
             teacher_validation: tuple[list[str], list[str]],
             calibration: tuple[list[str], list[str]], test: tuple[list[str], list[str]],
             clean_mask: list[bool], seed: int, config: dict) -> dict:
    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed * 10000 + size)
    np.random.seed(seed * 10000 + size)
    common = dict(revision=config["minilm_revision"], local_files_only=True,
                  trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(config["minilm_model"], **common)
    backbone = AutoModel.from_pretrained(config["minilm_model"], use_safetensors=True, **common)
    model = get_peft_model(backbone, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=.05,
        target_modules=["query", "value"]))
    head = torch.nn.Linear(backbone.config.hidden_size, len(LABELS))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": trainable, "lr": config["lora_learning_rate"]},
        {"params": head.parameters(), "lr": config["head_learning_rate"]}], weight_decay=.01)
    lookup = {label: i for i, label in enumerate(LABELS)}

    def predict(batch_texts: list[str]) -> list[str]:
        model.eval(); head.eval()
        output = []
        with torch.inference_mode():
            for offset in range(0, len(batch_texts), 32):
                batch = tokenizer(batch_texts[offset:offset + 32], padding=True, truncation=True,
                                  max_length=config["max_length"], return_tensors="pt")
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = functional.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1)
                output.extend(LABELS[i] for i in head(pooled).argmax(-1).tolist())
        return output

    start = perf_counter()
    for epoch in range(config["lora_epochs"]):
        model.train(); head.train()
        order = np.random.default_rng(seed * 10000 + size + epoch).permutation(size)
        for offset in range(0, size, config["batch_size"]):
            chosen = order[offset:offset + config["batch_size"]]
            batch = tokenizer([texts[i] for i in chosen], padding=True, truncation=True,
                              max_length=config["max_length"], return_tensors="pt")
            target = torch.tensor([lookup[labels[i]] for i in chosen], dtype=torch.long)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = functional.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1)
            loss = functional.cross_entropy(head(pooled), target)
            loss.backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
    train_seconds = perf_counter() - start
    teacher_pred = predict(teacher_validation[0])
    cal_pred = predict(calibration[0])
    start = perf_counter()
    test_pred = predict(test[0])
    inference_seconds = perf_counter() - start
    return {"name": "minilm_lora", "seed": seed, "training_size": size,
            "trainable_parameters": sum(p.numel() for p in trainable) + sum(p.numel() for p in head.parameters()),
            "total_backbone_parameters": sum(p.numel() for p in model.parameters()),
            "train_wall_seconds": train_seconds,
            "test_inference_wall_seconds": inference_seconds,
            "teacher_validation": scores(teacher_validation[1], teacher_pred),
            "calibration": scores(calibration[1], cal_pred),
            "test": scores(test[1], test_pred, clean_mask)}


def choose(candidates: list[dict]) -> dict:
    """Select using only independent teacher feedback, never scorer gold."""
    if not candidates:
        raise ValueError("no student candidates")
    return min(candidates, key=lambda row: (
        -row["teacher_validation"]["accuracy"], -row["teacher_validation"]["macro_f1"],
        row["trainable_parameters"], row["name"]))


def plot(summary: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    for name in summary["config"]["candidate_models"]:
        rows = [row for row in summary["means"] if row["name"] == name]
        x = [row["training_size"] for row in rows]
        for ax, key in zip(axes, ("test_accuracy", "test_macro_f1")):
            ax.plot(x, [100 * row[key] for row in rows], marker="o", label=name)
    axes[0].plot([row["training_size"] for row in summary["selected_means"]],
                 [100 * row["test_accuracy"] for row in summary["selected_means"]],
                 "k--", marker="x", label="validation-selected")
    for ax, ylabel in zip(axes, ("Official TREC test accuracy (%)", "Official TREC test macro F1 (%)")):
        ax.set(xlabel="Teacher-labeled training examples", ylabel=ylabel, xscale="log")
        ax.set_xticks(summary["config"]["training_sizes"])
        ax.set_xticklabels(summary["config"]["training_sizes"])
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Sample efficiency on a fixed held-out test (3 request orders)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/trec_student_ladder.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--teacher-cache", type=Path, default=Path("artifacts/teacher/trec6"))
    parser.add_argument("--summary", type=Path, default=Path("report/student_ladder_summary.json"))
    parser.add_argument("--figure", type=Path, default=Path("report/figures/student_ladder.png"))
    parser.add_argument("--progress", type=Path, default=Path("results/student-ladder/progress.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load(args.config)
    if (config["schema_version"] != 1 or
            sorted(config["training_sizes"]) != config["training_sizes"] or
            config["training_sizes"][0] < 2 or
            set(config["candidate_models"]) != {
                "minilm_lr", "minilm_lr_balanced", "bge_small_lr", "minilm_lora"}):
        raise ValueError("invalid student ladder config")
    import torch
    torch.set_num_threads(config["cpu_threads"])
    test_path = args.artifacts / "raw" / "TREC_10.label"
    test_text, test_labels = official_test(test_path, config["test_sha256"])
    calibration_dir = args.artifacts / "trec-s7"
    calibration_examples = read_inputs(calibration_dir / "calibration.jsonl")
    calibration_text = [e.text for e in calibration_examples]
    calibration_truth = truth(calibration_dir / "scorer" / "calibration.jsonl")
    calibration_labels = [calibration_truth[e.id] for e in calibration_examples]
    if len(calibration_examples) != 100:
        raise ValueError("expected independent 100-example calibration split")
    development = read_inputs(calibration_dir / "development.jsonl")
    validation_teacher = ReplayTeacher(args.teacher_cache)
    teacher_validation = []
    for example in development:
        try:
            teacher_validation.append((example, validation_teacher.query([example])[0]))
        except TeacherError as exc:
            if not str(exc).startswith("No matching annotation"):
                raise
    if len(teacher_validation) != 72:
        raise ValueError("expected 72 independently collected development teacher labels")
    teacher_validation_text = [example.text for example, _ in teacher_validation]
    teacher_validation_labels = [label.teacher_label for _, label in teacher_validation]
    teacher_validation_cost = sum(label.cost for _, label in teacher_validation)
    train_source = {normalized(line.split(" ", 1)[1]) for line in
                    (args.artifacts / "raw" / "train_5500.label").read_text(encoding="latin-1").splitlines()}
    clean_mask = [normalized(text) not in train_source for text in test_text]
    if sum(clean_mask) < 450:
        raise ValueError("unexpectedly high official-test text overlap")
    cache_key = {"config_sha256": sha256(args.config),
                 "teacher_ledger_sha256": sha256(args.teacher_cache / "ledger.jsonl"),
                 "test_sha256": sha256(test_path)}
    saved = load(args.progress) if args.resume and args.progress.exists() else {}
    if saved and saved.get("cache_key") != cache_key:
        raise ValueError("progress source hashes changed")
    completed = saved.get("completed", {})
    for seed in config["order_seeds"]:
        dataset = args.artifacts / f"trec-s{seed}"
        train_examples = read_inputs(dataset / "inputs.jsonl")[:max(config["training_sizes"])]
        train_text = [e.text for e in train_examples]
        released = ReplayTeacher(args.teacher_cache).query(train_examples)
        teacher_labels = [x.teacher_label for x in released]
        if any(label not in LABELS for label in teacher_labels):
            raise ValueError("invalid teacher label")
        for backbone in ("minilm", "bge_small"):
            names = ["minilm_lr", "minilm_lr_balanced"] if backbone == "minilm" else ["bge_small_lr"]
            if all(f"{seed}:{size}:{name}" in completed for size in config["training_sizes"] for name in names):
                continue
            start = perf_counter()
            features = frozen_features(backbone, train_text + teacher_validation_text + calibration_text + test_text, config)
            print(f"seed {seed} {backbone}: encoded {len(features)} texts in {perf_counter()-start:.1f}s", flush=True)
            n = len(train_text); v = len(teacher_validation_text); c = len(calibration_text)
            for size in config["training_sizes"]:
                for name in names:
                    key = f"{seed}:{size}:{name}"
                    if key in completed:
                        continue
                    completed[key] = frozen_run(name, features[:n], teacher_labels, size,
                                                (features[n:n+v], teacher_validation_labels),
                                                (features[n+v:n+v+c], calibration_labels),
                                                (features[n+v+c:], test_labels), clean_mask, seed)
                    print(key, completed[key]["test"]["accuracy"], flush=True)
        for size in config["training_sizes"]:
            key = f"{seed}:{size}:minilm_lora"
            if key not in completed:
                completed[key] = lora_run(train_text, teacher_labels, size,
                                          (teacher_validation_text, teacher_validation_labels),
                                          (calibration_text, calibration_labels),
                                          (test_text, test_labels), clean_mask, seed, config)
                print(key, completed[key]["test"]["accuracy"], flush=True)
            args.progress.parent.mkdir(parents=True, exist_ok=True)
            args.progress.write_text(json.dumps({"cache_key": cache_key, "completed": completed}, indent=2) + "\n")
    rows = list(completed.values())
    if len(rows) != len(config["order_seeds"]) * len(config["training_sizes"]) * len(config["candidate_models"]):
        raise ValueError("incomplete student ladder")
    selected = []
    for seed in config["order_seeds"]:
        for size in config["training_sizes"]:
            group = [row for row in rows if row["seed"] == seed and row["training_size"] == size]
            winner = choose(group)
            selected.append({"seed": seed, "training_size": size,
                             "selected_model": winner["name"],
                             "teacher_validation_agreement": winner["teacher_validation"]["accuracy"],
                             "gold_calibration_accuracy_after_selection": winner["calibration"]["accuracy"],
                             "test": winner["test"]})
    by_model_size = defaultdict(list)
    for row in rows:
        by_model_size[(row["name"], row["training_size"])].append(row)
    means = [{"name": name, "training_size": size,
              "test_accuracy": mean(x["test"]["accuracy"] for x in group),
              "test_macro_f1": mean(x["test"]["macro_f1"] for x in group),
              "no_overlap_accuracy": mean(x["test"]["no_train_text_overlap_accuracy"] for x in group),
              "calibration_accuracy": mean(x["calibration"]["accuracy"] for x in group)}
             # The calibration result is diagnostic, never used to select a model.
             for (name, size), group in sorted(by_model_size.items())]
    selected_means = [{"training_size": size,
                       "test_accuracy": mean(x["test"]["accuracy"] for x in selected
                                             if x["training_size"] == size)}
                      for size in config["training_sizes"]]
    result = {"config": config, **cache_key, "test_rows": len(test_text),
              "test_rows_without_train_text_overlap": sum(clean_mask),
              "calibration_rows": len(calibration_examples),
              "teacher_validation_rows": len(teacher_validation),
              "teacher_validation_annotation_cost_usd": teacher_validation_cost,
              "teacher_label_source": "frozen DeepSeek replay; no new API calls",
              "test_selection_rule": config["selection_rule"],
              "runs": sorted(rows, key=lambda x: (x["seed"], x["training_size"], x["name"])),
              "means": means, "selected": selected, "selected_means": selected_means}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(result, args.figure)


if __name__ == "__main__":
    main()
