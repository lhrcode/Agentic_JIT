# Agentic JIT

CS269 project on allocating teacher feedback in just-in-time AI compilation.

Person A owns the data, teacher, student, and system baselines. Person B owns query policies, experiment orchestration, and evaluation. The shared `src/contracts.py` and project plan will be added at M0.

The first B module implements equal-budget teacher query policies. Run its checks with:

```bash
python -m unittest discover -s tests/experiments -v
```

The policy selector reads only prediction IDs and confidence values. `src/policies/audit.py` currently defines an interim `Selection` record; A and B will move to the shared contract after it is agreed and committed.
