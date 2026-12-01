# Agentic JIT

CS269 project on allocating teacher feedback in just-in-time AI compilation.

Person A owns the data, teacher, student, and system baselines. Person B owns query policies, experiment orchestration, and evaluation. Start with the [中文交接指南](docs/HANDOFF_ZH.md), [项目规范](docs/PROJECT_PLAN_ZH.md), or [English project specification](docs/PROJECT_PLAN.md).

The first B module implements equal-budget teacher query policies. Run its checks with:

```bash
python -m unittest discover -s tests/experiments -v
```

The policy selector reads only prediction IDs and confidence values. `src/policies/audit.py` currently defines an interim `Selection` record; A and B will move to the shared contract after it is agreed and committed.

## Local mock experiment

The B-side runner and evaluator can be checked without an API key or A's runtime:

```bash
python -m unittest discover -s tests/experiments -v
python -m examples.mock_run
```

The second command writes `results/mock/events.json`, `metrics.json`, and three PNG figures. It uses six hand-written cases to verify sequencing and metrics; its mock teacher cost and accuracy are **not** project results. Install `requirements.txt` to generate PNGs. The runner receives no evaluation labels. It obtains teacher labels only through `teacher.query` after selecting IDs, trains only on released labels, and retrains after each complete batch.

The integrated example in `examples/runtime_replay.py` records teacher, embedding, fit, and inference costs. The system baseline CLI is `python -m src.baselines`. See [the system report](report/SYSTEM_ZH.md) for measured results and their scope.
