# Agentic JIT

CS269 project on learning a small classifier from an LLM teacher during a stream of requests. A owns the data, teacher, student, and system baselines; B owns query policies, replay, and evaluation. The shared interfaces and project protocol are in [docs/PROJECT_PLAN_ZH.md](docs/PROJECT_PLAN_ZH.md).

## What is implemented

The runner predicts a whole batch before revealing that batch's teacher labels. A policy chooses which requests to send to the teacher; only those labels enter later training. Ground-truth dataset labels are read by the scorer after replay. The implementation includes exact and semantic caches, a confidence cascade, frozen MiniLM/BGE encoders with logistic regression, Gemma 3 270M LoRA, random audits, a conserved-total adaptive query quota, audit-triggered retraining, and development-set student selection.

| Workload | Warmup | Scored stream | Online teacher budget | Main student |
| --- | ---: | ---: | ---: | --- |
| TREC, 6 classes | 200 | 4,000 (20 × 200) | 800 (40/batch) | Gemma 3 270M LoRA |
| Banking77, 77 classes | 385 | 1,540 (10 × 154) | 300 (30/batch) | BGE-small + weighted logistic regression |

Both workloads use three request orders (seeds 7, 19, 41) and recorded DeepSeek teacher answers. These are three orders of the same questions, not three independent datasets. The adaptive quota changes the number queried in each batch while conserving the stream total. The TREC held-out check uses final adapters from the exploratory adaptive-quota runs; it does not retrain on held-out questions.

## Verify the checkout

Use Python 3.11 from the repository root. These commands need no API key, dataset, or model download; they were verified on macOS Apple Silicon (117 tests passed, four skipped).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python -m unittest discover -s tests -q
python -m examples.mock_run
python -m src.baselines --fixture --retrain-every 4 --output results/baseline-fixture/results.json
```

## Reproduce the main experiments

The commands below replay recorded teacher answers; they do **not** call the API. The following inputs are deliberately Git-ignored and must be supplied separately. The source preparers verify the raw dataset hashes; the frozen teacher ledgers must match the SHA-256 values shown here. A new API annotation campaign can test the code, but it will not reproduce the recorded results exactly.

| Required local input | Expected location | SHA-256 / version |
| --- | --- | --- |
| TREC training questions | `artifacts/raw/train_5500.label` | `9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3` |
| TREC official test, needed for Gemma warmup pilot | `artifacts/raw/TREC_10.label` | `033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e` |
| Banking77 official CSVs and categories | `artifacts/raw/banking77/{train.csv,test.csv,categories.json}` | Checked by `banking77_jit prepare` |
| TREC DeepSeek ledger, including 72 development labels | `artifacts/teacher/trec6/ledger.jsonl` | `d888dc8a9d9b47ac935f82c334ccd16f8bb17aa58e18bad6769cdfff7d1eead5` |
| Banking77 DeepSeek ledger | `artifacts/teacher/banking77-deepseek-v2/ledger.jsonl` | `73c5768b6d71d0db719acdc27ba6fec0c12a68c520a35e505812cca7f4f4c0bc` |

MiniLM (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) and BGE-small (`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) must be present in the local Hugging Face cache because the replay uses `local_files_only=True`. Gemma scripts require a **complete** local `google/gemma-3-270m-it` snapshot whose directory name is the pinned revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`, including weights and tokenizer files, plus Apple MPS. A cache directory containing only `config.json` is insufficient.

With the runtime environment active, prepare the paired orders and run the MiniLM and Banking77 BGE policies:

```bash
for seed in 7 19 41; do
  python -m src.data.trec --raw artifacts/raw/train_5500.label --output "artifacts/trec-s${seed}" --order-seed "$seed"
done
python -m examples.banking77_jit prepare --raw artifacts/raw/banking77 --out artifacts/banking77
python -m src.teacher plan --input artifacts/trec-s7/inputs.jsonl --cache artifacts/teacher/trec6
python -m examples.banking77_jit plan
python -m examples.run_b_experiments --resume
python -m src.evaluation.campaign
for seed in 7 19 41; do
  python -m examples.banking77_jit replay --seed "$seed" --encoder bge --policy audit3 --out "results/banking77/s${seed}-bge-audit3"
done
```

Both `plan` commands should report zero new annotations. Stop if either reports missing labels; replay cannot silently fetch them.

In a **new** Python 3.11 environment, install the Gemma dependencies and set `GEMMA_SNAPSHOT` to the absolute path of the complete pinned snapshot. Keep this environment separate from `.venv`. Train warmup adapters before the online campaign:

```bash
python3.11 -m venv .venv-gemma
source .venv-gemma/bin/activate
python -m pip install -r requirements-gemma-online-mps.txt
GEMMA_SNAPSHOT=/absolute/path/to/snapshots/ac82b4e820549b854eebf28ce6dedaf9fdfa17b3
for seed in 7 19 41; do
  python -m examples.run_gemma_lora_pilot --model-path "$GEMMA_SNAPSHOT" --train-size 200 --epochs 5 --seed "$seed"
done
python -m examples.run_gemma_online_campaign --repo . --model-path "$GEMMA_SNAPSHOT" --out results/gemma-online-campaign
python -m examples.summarize_gemma_online_campaign --repo . --campaign results/gemma-online-campaign
for seed in 7 19 41; do
  python -m examples.run_gemma_online --repo . --model-path "$GEMMA_SNAPSHOT" --seed "$seed" --policy conserved_audit4 --out "results/trec-gemma-conserved/s${seed}"
done
python -m examples.summarize_trec_conserved_budget
```

Banking77 Gemma also needs one warmup adapter per seed before its replay. With the Gemma environment still active:

```bash
for seed in 7 19 41; do
  python -m examples.run_banking77_gemma warmup --model-path "$GEMMA_SNAPSHOT" --seed "$seed" --out "results/banking77-gemma/s${seed}-warmup"
  python -m examples.run_banking77_gemma replay --model-path "$GEMMA_SNAPSHOT" --seed "$seed" --warmup "results/banking77-gemma/s${seed}-warmup" --trigger every --out "results/banking77-gemma/s${seed}-every"
done
```

The adaptive BGE, triggered-retraining, model-selection, and label-count analyses have separate entry points in `examples/` and checked aggregate JSON in `report/`. Their summary scripts require the corresponding fixed and adaptive run directories; they are not standalone first steps. System baselines, including the separately installed Strands Decider, are documented in [docs/baselines.md](docs/baselines.md).

The TREC holdout starts with `python -m examples.prepare_trec_holdout --repo . --out <holdout-dir>`, which produces 952 unused rows. The reported 940-row subset excludes 12 earlier sandbox attempts with unknown billing and requires its separately collected `inputs_unattempted.jsonl`, `truth_unattempted.jsonl`, and `teacher_unattempted/ledger.jsonl`, plus the three final adapters under `results/trec-gemma-conserved/s{seed}/final_adapter`. These private inputs are not in Git. Evaluate them in the separate `requirements-trec-holdout.txt` environment with `python -m examples.evaluate_trec_holdout --repo . --holdout <holdout-dir> --model-path "$GEMMA_SNAPSHOT" --out <output-dir>`.

Checked aggregate results and source hashes are in `report/`. A fresh clone can run the verification commands immediately. With the ignored inputs supplied, clean-checkout seed-7 replays reproduced returned accuracy of 79.025% (TREC MiniLM), 74.351% (Banking77 BGE), and 86.100% (TREC Gemma); compute times depend on the machine. The complete three-order research campaign has not been rerun in a clean clone.

## Reading the results

Under the fixed 40/200 TREC policy, online Gemma returned 86.375% accuracy versus 86.725% for teacher-only service, with 1,000 versus 4,200 teacher calls including warmup. On Banking77, fixed BGE with three audits per batch returned 75.108% versus the teacher's 75.325%, with 685 versus 1,925 calls. The exploratory TREC adaptive-quota Gemma result was 86.508% under the same 1,000-call budget; Banking77 did not show a consistent adaptive-quota gain. The post-stream TREC holdout is a separate offline routing check.

Costs are *modeled*: recorded teacher token fees plus measured student compute seconds at an assumed rate. The report values TREC MiniLM CPU work at $0.10/hour and Gemma MPS work at $1/hour; the Banking77 BGE cost comparison also assumes $1/hour for CPU time. The $0.02731 Banking77 BGE estimate is $0.02420849 in teacher fees plus 11.15976 CPU seconds at $1/hour, against a $0.06738082 matched-warmup teacher baseline. These are not cloud invoices. The paper's TeX, prose, and figures are maintained outside this repository.
