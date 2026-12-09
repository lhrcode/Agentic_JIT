"""Summarize the matched Gemma LoRA fixed-test and frozen-future-stream pilot."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean


ROOT = Path("results/gemma3-lora-pilot")
BASELINE = Path("report/student_ladder_summary.json")
OUTPUT = Path("report/gemma3_lora_pilot_summary.json")
REPORT = Path("report/GEMMA3_LORA_PILOT_ZH.md")
SEEDS = (7, 19, 41)
SIZES = (200, 1000)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def main() -> None:
    baseline = load(BASELINE)
    rows = []
    source_ids = set()
    for size in SIZES:
        for seed in SEEDS:
            run = ROOT / f"s{seed}-n{size}-e5"
            fit = load(run / "metrics.json")
            replay = load(run / "future_stream.json")
            if fit["seed"] != seed or replay["seed"] != seed or fit["training_size"] != size:
                raise ValueError("mismatched pilot result")
            expected_future = 4200 - size
            expected_calls = size + (expected_future // 200) * 40
            if (replay["future_scored_requests"] != expected_future or
                    replay["total_teacher_calls_including_training"] != expected_calls or
                    len(replay["records"]) != expected_future or
                    replay["always_teacher_4000_accuracy"] != 0.86725):
                raise ValueError("unexpected replay horizon, budget, or teacher reference")
            source_ids.add((fit["model_revision"], fit["model_local_config_sha256"],
                            fit["teacher_ledger_sha256"], fit["test_sha256"]))
            rows.append({"seed": seed, "training_size": size,
                         "official_test_accuracy": fit["test"]["accuracy"],
                         "official_test_macro_f1": fit["test"]["macro_f1"],
                         "official_test_no_overlap_accuracy": fit["test"]["no_train_text_overlap_accuracy"],
                         "calibration_accuracy": fit["calibration"]["accuracy"],
                         "teacher_validation_agreement": fit["teacher_validation"]["accuracy"],
                         "train_wall_seconds": fit["train_wall_seconds"],
                         "future_student_accuracy": replay["future_student_accuracy"],
                         "future_routed_accuracy": replay["future_routed_accuracy"],
                         "overall_4000_returned_accuracy": replay["overall_4000_returned_accuracy"],
                         "teacher_calls_including_training": replay["total_teacher_calls_including_training"],
                         "student_share": replay["student_share_of_all_4000_scored_requests"],
                         "future_inference_wall_seconds": replay["inference_wall_seconds"]})
    if len(source_ids) != 1:
        raise ValueError("pilot runs used different model, teacher, or test sources")
    means = {}
    keys = [k for k in rows[0] if k not in ("seed", "training_size")]
    for size in SIZES:
        group = [row for row in rows if row["training_size"] == size]
        means[str(size)] = {key: mean(row[key] for row in group) for key in keys}
    baselines = {}
    for size in SIZES:
        baselines[str(size)] = {}
        for name in ("minilm_lora", "bge_small_lr"):
            group = [row for row in baseline["runs"] if row["training_size"] == size and
                     row["seed"] in SEEDS and row["name"] == name]
            if len(group) != 3:
                raise ValueError("incomplete baseline")
            baselines[str(size)][name] = {
                "official_test_accuracy": mean(row["test"]["accuracy"] for row in group),
                "calibration_accuracy": mean(row["calibration"]["accuracy"] for row in group),
            }
    result = {
        "scope": "exploratory one-time Gemma 3 270M LoRA pilot; three request orders, matched DeepSeek labels; not the formal continual JIT experiment",
        "model_id": "google/gemma-3-270m-it",
        "model_revision": rows and load(ROOT / "s7-n200-e5" / "metrics.json")["model_revision"],
        "trainable_parameters": load(ROOT / "s7-n200-e5" / "metrics.json")["trainable_parameters"],
        "protocol": {"teacher_label_counts": list(SIZES), "seeds": list(SEEDS),
                     "epochs": 5, "lora_rank": 8, "batch_size": 8, "max_length": 64,
                     "future_teacher_budget": "40 lowest-confidence items per 200; no future retraining",
                     "evaluation": "official TREC 500 test, 489 rows excluding all raw-train text overlaps; independent 100-row gold calibration; 72 DeepSeek development labels; later scored stream"},
        "per_seed": rows, "means": means, "matched_existing_baselines": baselines,
        "limitations": ["Gemma was tried after seeing earlier student results; model choice is exploratory",
                        "All seeds share the same official test and 100-row calibration set",
                        "The later-stream replay freezes each trained adapter; it is not the formal batchwise retraining loop",
                        "Model loading, MPS time, and API usage have not been combined into a deployment cost estimate",
                        "The teacher's 86.725% on the 4000-request stream is not comparable to official TREC test percentages"]}
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Gemma 3 270M LoRA 快速对照（探索性）", "",
             "使用已获授权的 `google/gemma-3-270m-it` 固定修订，在本机 M4 Pro 的 MPS 上训练。和既有模型阶梯使用同一 DeepSeek 教师账本、三个请求顺序、相同的前 N 个教师标签。LoRA rank 8，作用于 attention q/v；新六分类头一起训练。每次从原始模型重新开始，5 epoch，batch 8，最长 64 token（本批所用 1,800 个问题最长 34 token，未截断）。没有新增付费教师调用。", "",
             "## 固定测试集", "",
             "| 教师标签 | 模型 | 官方测试集 500 题准确率 | 独立校准集 100 题准确率 |", "| ---: | --- | ---: | ---: |"]
    for size in SIZES:
        m = means[str(size)]
        lines.append(f"| {size} | Gemma 3 270M LoRA | **{pct(m['official_test_accuracy'])}** | **{pct(m['calibration_accuracy'])}** |")
        for name, label in (("minilm_lora", "MiniLM LoRA"), ("bge_small_lr", "BGE-small + LR")):
            b = baselines[str(size)][name]
            lines.append(f"| {size} | {label} | {pct(b['official_test_accuracy'])} | {pct(b['calibration_accuracy'])} |")
    lines += ["", "三种顺序的平均值。官方测试集中 11 题与原始训练来源规范化文本重合；排除后 489 题的 Gemma 均值在 JSON 中单列。不同数据集的百分比不能直接与 DeepSeek 在 4,000 条评分流上的 86.725% 比较。", "",
              "## 后续评分流：一次编译后固定模型", "",
              "先用前 200 或 1,000 个请求的教师标签训练一次。对后续每批 200 条，模型先预测，再只把最低置信度的 40 条交给冻结 DeepSeek 账本；**后续不重训**。N=1,000 包含 200 预热和前 800 条评分请求，因而该行的整流学生覆盖率为 64%。", "",
              "| 训练标签 | 后续流学生独答准确率 | 4,000 评分请求最终准确率 | 总教师调用（含训练） | 4,000 评分请求的学生覆盖率 |", "| ---: | ---: | ---: | ---: | ---: |"]
    for size in SIZES:
        m = means[str(size)]
        lines.append(f"| {size} | {pct(m['future_student_accuracy'])} | **{pct(m['overall_4000_returned_accuracy'])}** | {m['teacher_calls_including_training']:.0f} | {pct(m['student_share'])} |")
    lines += ["", "### 各顺序的整流返回准确率", "",
              "| 训练标签 | 顺序 7 | 顺序 19 | 顺序 41 |", "| ---: | ---: | ---: | ---: |"]
    for size in SIZES:
        by_seed = {row["seed"]: row for row in rows if row["training_size"] == size}
        lines.append(f"| {size} | {pct(by_seed[7]['overall_4000_returned_accuracy'])} | {pct(by_seed[19]['overall_4000_returned_accuracy'])} | {pct(by_seed[41]['overall_4000_returned_accuracy'])} |")
    lines += ["", "同一 4,000 请求评分流中，始终问 DeepSeek 的准确率为 **86.725%**、总教师调用为 4,200（含 200 预热）。N=200 的 Gemma 方案与原 B 的 40/200 方案都有 1,000 次总教师调用和 80% 小模型覆盖率；最终返回准确率分别为 **83.875%** 和 **79.075%**，相差 4.8 个百分点。两者的学生架构和训练时机不同：Gemma 只编译一次，原 B 每批重训，不能把差额归因于单一改动。这项新回放不是原 B 正式实验的事先设定策略。", "",
              "## 解释和边界", "",
              f"Gemma 可训练参数约 {result['trainable_parameters']:,}；其余基座参数冻结。训练时间和后续推理时间见 JSON，但尚未把本机 MPS 占用、模型加载、硬件折旧与教师 token 成本合为一个可比的部署成本。模型在看到先前 MiniLM/BGE 结果后才加入，属于事后探索。要作为最终自动 JIT 策略，下一步应先在独立开发集决定是否采用 Gemma，再在新测试流上评估，并测量重训或一次编译的完整成本。", "",
              "## 复现", "",
              "先在 Hugging Face 接受 Gemma 使用条款，安装 `requirements-gemma-lora.txt` 并取得固定修订 `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3` 的本地模型快照。模型基座权重不随结果文件分发。随后在仓库根目录运行：", "",
              "```bash",
              "python -m examples.run_gemma_lora_pilot --model-path <local_snapshot_path> --seed 7 --train-size 200 --epochs 5 --device mps",
              "python -m examples.evaluate_gemma_lora_pilot --model-path <local_snapshot_path> --seed 7 --train-size 200 --epochs 5 --device mps",
              "python -m examples.summarize_gemma_lora_pilot",
              "```", "",
              "把 `--seed` 设为 7、19、41，并把 `--train-size` 设为 200、1000，即可重跑全部六组。模型修订、教师账本及测试文件 SHA-256 见各运行的 `metrics.json`。"]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT, REPORT)


if __name__ == "__main__":
    main()
