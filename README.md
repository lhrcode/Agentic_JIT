# Agentic JIT

CS269 project on learning a small classifier from an LLM teacher during a stream of requests. A owns the data, teacher, student, and system baselines; B owns query policies, replay, and evaluation. The shared interfaces and project protocol are in [docs/PROJECT_PLAN_ZH.md](docs/PROJECT_PLAN_ZH.md).

## What is implemented

The runner predicts a whole batch before revealing that batch's teacher labels. A policy chooses which requests to send to the teacher; only those labels enter later training. Ground-truth dataset labels are read by the scorer after replay. The implementation includes exact and semantic caches, a confidence cascade, frozen MiniLM/BGE encoders with logistic regression, Gemma 3 270M LoRA, random audits, a conserved-total adaptive query quota, audit-triggered retraining, and development-set student selection.

| Workload | Warmup | Scored stream | Online teacher budget | Main student |
| --- | ---: | ---: | ---: | --- |
| TREC, 6 classes | 200 | 4,000 (20 × 200) | 800 (40/batch) | Gemma 3 270M LoRA |
| Banking77, 77 classes | 385 | 1,540 (10 × 154) | 300 (30/batch) | BGE-small + weighted logistic regression |

Both workloads use three request orders (seeds 7, 19, 41) and recorded DeepSeek teacher answers. These are three orders of the same questions, not three independent datasets. The adaptive quota changes the number queried in each batch while conserving the stream total. The TREC held-out check uses final adapters from the exploratory adaptive-quota runs; it does not retrain on held-out questions.

## Quick verification

From the repository root, with Python and the dependencies in `requirements-runtime.txt`:

```bash
python -m pip install -r requirements-runtime.txt
python -m unittest discover -s tests -q
python -m examples.mock_run
```

These checks need no API key. The full experimental replays require the pinned source data, a local frozen teacher ledger, and downloaded model weights. They live under Git-ignored `artifacts/` and `results/`. TREC preparation is `python -m src.data.trec --output artifacts/trec-s7 --order-seed 7`; Banking77 preparation is `python -m examples.banking77_jit prepare --raw artifacts/raw/banking77 --out artifacts/banking77`. Both preparers verify the expected source hashes. Paid teacher annotation is an explicit, separately bounded command.

## Experiment and result map

The entries below identify scripts, not complete commands for reproducing the reported numbers. Full runs need the ignored source data, teacher ledger, and model weights described above. `src.baselines` requires `--fixture` or explicit input paths (see [docs/baselines.md](docs/baselines.md)); `summarize_conserved_budget.py` requires completed Banking77 fixed and adaptive runs. Gemma scripts need the separate dependencies in `requirements-gemma-online-mps.txt`, and the TREC held-out evaluator uses `requirements-trec-holdout.txt`; `requirements-runtime.txt` covers only the Quick verification commands.

| Question | Reproduction entry point | Aggregate result |
| --- | --- | --- |
| Teacher and system baselines | `python -m src.baselines` | `report/deepseek_summary.json`, `report/full_system_summary.json` |
| TREC equal-budget routing | `examples/run_b_experiments.py` | `report/b_experiment_summary.json` |
| TREC online Gemma and adaptive quota | `examples/run_gemma_online_campaign.py`, `examples/run_gemma_online.py` | `report/gemma_online_summary.json`, `report/trec_gemma_conserved_budget_summary.json` |
| Banking77 BGE, Gemma, and label-count ladder | `examples/banking77_jit.py`, `examples/run_banking77_gemma.py`, `examples/banking77_ladder.py`, `examples/banking77_gemma_label_ladder.py` | `report/banking77_jit_summary.json`, `report/banking77_training_trigger_summary.json`, `report/banking77_ladder.json`, `report/banking77_gemma_ladder_summary.json` |
| Adaptive quota and model choice | `examples/summarize_conserved_budget.py`, `examples/run_gemma_model_selector.py`, `examples/run_banking77_model_selector.py` | `report/banking77_conserved_budget_summary.json`, `report/model_selector_summary.json` |
| Paired audit and cost analysis | `examples/analyze_paired_audit_cost.py` | `report/paired_audit_cost_summary.json` |
| Fixed TREC held-out evaluation | `examples/prepare_trec_holdout.py`, `examples/evaluate_trec_holdout.py` | `report/trec_holdout_summary.json` |

The held-out evaluator needs a separately collected 940-row teacher ledger and the three saved final Gemma adapters; these inputs are not distributed in Git. The aggregate files record source hashes and are sufficient to check reported values, but rerunning model inference requires the ignored inputs. `requirements-gemma-online-mps.txt` and `requirements-trec-holdout.txt` record the separate local Gemma environments.

## Reading the results

Under the fixed 40/200 TREC policy, online Gemma returned 86.375% accuracy versus 86.725% for teacher-only service, with 1,000 versus 4,200 teacher calls including warmup. On Banking77, fixed BGE with three audits per batch returned 75.108% versus the teacher's 75.325%, with 685 versus 1,925 calls. The exploratory TREC adaptive-quota Gemma result was 86.508% under the same 1,000-call budget; Banking77 did not show a consistent adaptive-quota gain. The post-stream TREC holdout is a separate offline routing check.

Costs are *modeled*: recorded teacher token fees plus measured student compute seconds at an assumed rate. The report values TREC MiniLM CPU work at $0.10/hour and Gemma MPS work at $1/hour; the Banking77 BGE cost comparison also assumes $1/hour for CPU time. The $0.02731 Banking77 BGE estimate is $0.02420849 in teacher fees plus 11.15976 CPU seconds at $1/hour, against a $0.06738082 matched-warmup teacher baseline. These are not cloud invoices. The paper's TeX, prose, and figures are maintained outside this repository.
