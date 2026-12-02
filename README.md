# Agentic JIT

CS269 project on allocating teacher feedback in just-in-time AI compilation.

Person A owns the data, teacher, student, and system baselines. Person B owns query policies, experiment orchestration, and evaluation. Start with the [中文交接指南](docs/HANDOFF_ZH.md), [项目规范](docs/PROJECT_PLAN_ZH.md), or [English project specification](docs/PROJECT_PLAN.md).

The B modules implement equal-budget teacher query policies, a batch runner, and
ground-truth evaluation. Run their checks with:

```bash
python -m unittest discover -s tests/experiments -v
```

The policy selector reads only prediction IDs and confidence values. It returns
the shared `src.contracts.Selection` record.

## Local mock experiment

The B-side runner and evaluator can be checked without an API key or A's runtime:

```bash
python -m unittest discover -s tests/experiments -v
python -m examples.mock_run
```

The second command writes `results/mock/events.json`, `metrics.json`, and three PNG figures. It uses six hand-written cases to verify sequencing and metrics; its mock teacher cost and accuracy are **not** project results. Install `requirements.txt` to generate PNGs. The runner receives no evaluation labels. It obtains teacher labels only through `teacher.query` after selecting IDs, trains only on released labels, and retrains after each complete batch.

The integrated example in `examples/runtime_replay.py` records teacher, embedding,
fit, inference, and batch replay timings. The system baseline CLI is
`python -m src.baselines`. See [the system report](report/SYSTEM_ZH.md) and
[B's paired experiment report](report/EXPERIMENTS_ZH.md) for measured results and
their scope. The [frozen B config](configs/trec_deepseek_b.json) runs three paired
seeds and four policies without new teacher API calls:

```bash
python -m pip install -r requirements-runtime.txt
python -m examples.run_b_experiments
python -m src.evaluation.campaign
```

Place the privately shared DeepSeek `ledger.jsonl` in
`artifacts/teacher/trec6/` and download the pinned public MiniLM weights once
before the campaign; the run itself uses local model files. Raw inputs and runs
are excluded from Git, while the report includes a compact summary and figures.

## Exploratory extensions

The [exploratory report](report/EXTENSIONS_ZH.md) adds an independently replayed
confidence-threshold curve, a fixed-test sample-efficiency comparison of four
small student candidates (including MiniLM LoRA), teacher-feedback model
selection, and error-loss / owned-hardware sensitivity. These extensions do
not replace the frozen equal-budget experiment above. They reuse the existing
DeepSeek teacher ledger and make no new API calls.

The [class-balanced budget ablation](report/BALANCED_BUDGET_ZH.md) independently
replays the online loop with a balanced logistic head and 20, 40, 60, or 80
teacher queries per batch. It is exploratory and uses the same frozen teacher
ledger without new API calls. The same report includes an integrated automatic
student selector: after each batch, it chooses plain MiniLM LR, balanced MiniLM
LR, or BGE-small LR using only independent teacher-labeled development examples,
then routes the next batch by confidence under the fixed teacher budget.
The [automatic routing economics report](report/AUTO_ROUTING_ECONOMICS_ZH.md)
compares a 0.95 confidence threshold with a 40-call cap and reprices API,
training, inference, and an illustrative owned-hardware scenario.

```bash
python -m pip install -r requirements-student-ladder.txt
python -m examples.run_threshold_sweep
python -m examples.run_student_ladder
python -m examples.analyze_economics
python -m unittest discover -s tests/experiments -v
```

The ladder also needs the pinned public BGE-small weights and the [official TREC
test file](https://cogcomp.seas.upenn.edu/Data/QA/QC/TREC_10.label) at
`artifacts/raw/TREC_10.label`; the script verifies its SHA-256. Public model
weights are downloaded once before running offline. The separate live Strands
`@ai_function` teacher is documented in [the integration guide](docs/AI_FUNCTION_ZH.md).
It uses a different prompt and ledger, so the frozen DeepSeek replay results
remain separate.

The [Gemma 3 270M LoRA pilot](report/GEMMA3_LORA_PILOT_ZH.md) adds a
three-seed, once-compiled student comparison at 200 and 1,000 teacher labels.
Its fixed 40/200 fallback reaches 83.875% and 85.792% final stream accuracy,
respectively; training and MPS inference are not yet included in comparable
deployment dollars. The separate [online Gemma LoRA experiment](report/GEMMA_ONLINE_ZH.md)
continues training after each of 20 batches on cumulative teacher labels. At the
same 40/200 budget, its three-order mean final accuracy is 86.375% with 80%
student coverage. The repository includes its experiment code, config, compact
summary and figures; replay ledgers, per-request logs and model adapters remain
in the separately shared local replay bundle. See [B's handoff](docs/B_HANDOFF_ZH.md) for ownership,
reproduction, and review, and [future work](report/FUTURE_WORK_ZH.md) for the
remaining validation and integration experiments.
