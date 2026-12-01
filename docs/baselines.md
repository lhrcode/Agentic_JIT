# System baselines

`src.baselines` implements the course's system comparisons independently of Person B's equal-budget query-policy runner. Every method receives the same ordered warm-up and scored request IDs. The runtime accepts only input ID/text records; evaluation labels are joined afterward by `score_run`.

| Method | Behavior | Teacher feedback |
| --- | --- | --- |
| `always_teacher` | Return the teacher's answer for every request. | Every warm-up and stream request. |
| `exact_cache` | Exact text-key lookup, with no normalization. | Populate the cache only when a sequential miss is queried. |
| `semantic_cache` | Frozen embeddings, cosine nearest neighbor, fixed threshold. | Populate only on a miss. A cache hit never acquires the hidden teacher label. |
| `fixed_student` | Fit the embedding classifier once on warm-up teacher labels. | Warm-up only; no later updates. |
| `threshold_cascade` | Predict first; query below the confidence threshold. Retrain after each configured number of stream requests if new teacher labels exist. | Warm-up and uncertain cases only. |
| `decider` | Native Strands Decider typed choice inference with label descriptions and no task-specific fitting. | None. |

Caches start empty and process warm-up sequentially, so they do not receive free teacher annotations. The fixed student and cascade both query all warm-up examples and use identical student settings. A final retrain that cannot affect any later request is omitted. A cache hit, student output, or evaluation label is never added as a new training label.

## Offline smoke test

From the repository root, after installing the main requirements:

```bash
python -m unittest discover -s tests/runtime -p "test_baseline*.py" -v
python -m src.baselines --fixture --retrain-every 4 --output artifacts/baseline-fixture/results.json
```

This runs the first five methods without API keys, network calls, or model downloads. The small hand-written fixture uses deterministic hashing features and synthetic teacher costs. Its scores and break-even points validate program behavior; they are not research results. Decider is deliberately explicit because it downloads and loads a real checkpoint.

## Run on real inputs and replayed teacher annotations

Inputs are separate JSONL files:

```text
warmup.jsonl and stream.jsonl: {"id":"request-1","text":"Where is Paris?"}
truth.jsonl:                  {"id":"request-1","label":"LOC"}
teacher.jsonl:                {"id":"request-1","teacher_label":"LOC","input_tokens":90,
                              "output_tokens":1,"cost":0.0001,"latency_ms":120.0,"status":"ok"}
```

Each JSONL record occupies one line. Teacher records may include `text` or `text_sha256` for input validation. The shared recorded-teacher adapter validates an entire query batch before releasing it. The runtime never falls back to the truth file for missing teacher annotations. Warm-up and scored IDs must be unique and disjoint. The CLI rejects label columns in input files.

```bash
python -m src.baselines --warmup artifacts/data/warmup.jsonl --stream artifacts/data/stream.jsonl --truth artifacts/data/scorer/truth.jsonl --teacher-records artifacts/teacher.jsonl --offline --retrain-every 200 --output artifacts/baselines/results.json
```

For annotations created by the DeepSeek adapter, replace `--teacher-records` with `--teacher-cache artifacts/teacher-cache`. Each method gets a fresh replay access ledger. See [teacher.md](teacher.md) for annotation, budgets and the separate actual-spending ledger.

The default encoder is pinned MiniLM. `--offline` requires its weights to be cached already. `--encoder hashing` is available for debugging and must be labeled as a lexical-feature experiment. `--embedding-cache` controls the reusable vector cache; each method gets a fresh logical cache session so reuse across experiments does not erase its independent deployment cost.

Select methods with, for example, `--methods always_teacher fixed_student threshold_cascade`. The CLI records input-file hashes, settings, all request events, component usage and summaries in one JSON artifact. Outputs remain local and ignored by Git.

## Native zero-shot Strands Decider

The adapter uses the official `strands_decider.core.Request` and `strands_decider.decision.load_decision_engine`, verified on 2026-11-30. This checkpoint has a specialized decision readout; it is not loaded with a generic sequence-classification or generation pipeline. It receives one `choice` question containing the six TREC labels and their natural-language descriptions. No labeled examples are supplied.

Default model: `StrandsAgents/strands-decider-E2B-gemma4-v2-2611`, pinned to revision `eca68159a790d1e7ff93559d166dc3fbe24d5975`. The official model card documents approximately 10.3 GB of weights and a 24 GB GPU configuration; CPU inference is also supported. Install the optional runtime separately:

```bash
python -m venv .venv-decider
# Activate this environment with the command appropriate to your shell.
python -m pip install -r src/baselines/requirements-decider.txt
python -m src.baselines --methods decider --warmup artifacts/data/warmup.jsonl --stream artifacts/data/stream.jsonl --truth artifacts/data/scorer/truth.jsonl --decider-device cuda --output artifacts/baselines/decider.json
```

A local downloaded snapshot can be supplied with `--decider-model /path/to/snapshot`; preserve `--decider-revision` in the run manifest. Run Decider separately from MiniLM if their dependency versions conflict. Its model-loading time is recorded once, followed by serial request inference. The common `Prediction.confidence` is maximum option probability. The SDK's native confidence is chance-adjusted, so it is preserved separately rather than silently substituted. The SDK rounds probabilities to four decimals; the adapter validates that bounded rounding and renormalizes while preserving its choice on ties.

Sources: [official E2B model card](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611), [native decision engine](https://github.com/strands-labs/strands-decider/blob/main/src/strands_decider/decision.py), and [v2 training data card](https://github.com/strands-labs/strands-decider/blob/main/docs/data-card.md).

Zero-shot here means no local adaptation or demonstrations. It does **not** establish that TREC was absent from upstream training. The older [Hobson v21 model card](https://huggingface.co/StrandsAgents/strands-decider-2B-hobson-v21) explicitly lists `SetFit/TREC-QC`; the selected v2 model describes a different, much broader data mix. Exact TREC overlap for the selected checkpoint has not been established. Report this limitation instead of claiming a contamination-free benchmark.

## Accounting and interpretation

Costs start with the first warm-up request, but accuracy uses scored-stream IDs only. Summaries separate warm-up and stream costs and count both total and scored teacher calls. Token counts include teacher and Decider inference, with teacher totals also exposed separately. There is no extrapolation from synthetic prices to real savings.

Teacher replay reports the original annotation's deployment-cost estimate and recorded latency. Its wall-clock replay time is separately measured and is not presented as real API latency. Actual offline annotation expenditure and paid retries remain in the teacher's ledger; do not sum replay costs across policies to claim actual cash spending.

Student usage records include exclusive embedding and classifier work. The baseline sums each record's `deployment_cost` once. Inclusive fit/predict timers are retained for inspection but never charged a second time. Embedding cache records carry original computation into each independent simulated deployment while charging lookup/storage overhead separately. Cache lookup/insertion, model fitting and local inference are also timed. Python startup and report serialization are outside the component valuation.

`--compute-cost-per-hour` supplies an explicit valuation for measured local work. The default zero means **compute is unpriced**, not economically free. Both the student/encoder factory and baseline runner must receive the same rate when using the library. If teacher annotations also have zero price, no monetary conclusion can be drawn. Preserve raw timings for later transparent repricing.

`break_even` requires an always-teacher reference with exactly the same ordered IDs and warm-up boundary. It reports the first scored request at which cumulative deployment cost is strictly smaller, and separately the first crossover that remains cheaper through the observed horizon. Request numbers include warm-up. `null` means no such observed crossing, not that a future crossing is impossible. Pair every cost comparison with ground-truth accuracy.

The threshold baseline skips a final retrain after the last request because it cannot affect the observed horizon. B's batched runner may retain that final fit for continuation readiness. Match this choice before comparing their cumulative costs; `final_fit_policy` records the baseline's convention. Physical local compute cost is also exposed separately from independent-deployment cost and from the teacher's actual annotation spending ledger.

## Price a local CPU and GPU scenario

After the full local Qwen annotation and baseline jobs finish, price their existing logs without any new inference:

```bash
python -m src.baselines.price_local --runs artifacts/trec-full/qwen-baselines.json artifacts/trec-full/decider-results.json --qwen-manifest artifacts/trec-full/qwen.manifest.json --cpu-per-hour 0.10 --gpu-per-hour 1.00 --output artifacts/trec-full/local-price-scenario.json
```

These prices are illustrative assumptions, not a hardware invoice. The calculation values recorded elapsed time as reserved-resource time: each teacher-using method pays Qwen's measured `load_ms` once plus its queried records' original teacher latency; Decider pays its own recorded load and serial inference times. MiniLM, logistic regression and cache operations use exclusive CPU deployment computation, cold setup and I/O overhead. Inclusive wall timers are never added again.

The tool requires the Qwen annotation hash to match the manifest and every method's ordered request horizon to match. It rejects old embedding logs that omit setup/overhead accounting, missing model-load times, unexpected operations, and a CPU/GPU placement that contradicts this scenario. An older Qwen manifest can use an explicit **measured** `--qwen-load-ms` override; do not invent one. The output preserves scores, contains per-request scenario costs, and recomputes first and sustained strict break-even against always-Qwen. Source artifacts remain unchanged. Idle capacity, download time, Python/report startup and power bills are outside this scenario.

## Library integration

```python
from src.baselines import run_baseline, score_run, break_even

run = run_baseline(
    "threshold_cascade", warmup=warmup, stream=stream,
    labels=("ABBR", "DESC", "ENTY", "HUM", "LOC", "NUM"),
    teacher=fresh_teacher, student=fresh_student,
    threshold=0.8, retrain_every=200, hourly_compute_cost=compute_rate,
)
summary = score_run(run, truth_by_id)  # scorer-only ground truth
# compare = break_even(run, always_teacher_run)
```

For semantic caching, supply a fresh `encoder`. For Decider, supply `decider=StrandsDecider(...)`. Use a fresh model, teacher release ledger and encoder cache session for every method/seed. This module does not implement or replace B's audit-policy loop.

## Validation performed

The API-free tests cover sequential cache population, no hidden-label use on semantic hits, fixed-student training, prediction-before-retraining order, exclusive cost accounting, ground-truth separation, replay rejection of evaluation-label columns, horizon alignment and the native Decider request/rounding contract.

A local TREC smoke run used the same 24 warm-up and 48 scored requests across methods. With local Qwen teacher replay and frozen MiniLM, always-teacher, exact cache, semantic cache at 0.9 and cascade at 0.8 each returned 21/48 correct; the fixed student returned 10/48. The cascade queried all 48 scored cases and the caches had no scored hits. Native Decider returned 38/48 correct on that same scored stream. This verifies real integration, not statistical superiority or a successful audit extension. Prices were unset, so the run does not support a monetary break-even finding. Configuration and event files are under the ignored `artifacts/trec-pilot/` directory.

The same frozen Decider checkpoint and prompt also completed the full 200-request warm-up plus 4,000-request scored stream: 3,361/4,000 correct (84.025%), with mean scored serial response wall time about 70.28 ms on the local RTX 5090 Laptop GPU. It made no teacher calls. The full raw events, usage, source-file hashes and native engine metadata are in `artifacts/trec-full/decider-results.json`. This is one stream ordering and remains subject to the upstream training-exposure caveat above.

The full local Qwen comparison and the postprocessed scenario are saved in `artifacts/trec-full/qwen-baselines.json` and `artifacts/trec-full/local-price-scenario.json`. At illustrative prices of CPU $0.10/hour and GPU $1.00/hour:

| Method | Scored accuracy | Total teacher calls | Scenario total USD | First / sustained cheaper request |
|---|---:|---:|---:|---:|
| Always Qwen | 53.450% | 4,200 | $0.03314723 | None |
| Exact cache | 53.450% | 4,147 | $0.03272590 | 201 / 201 |
| Semantic cache | 53.125% | 3,938 | $0.03241833 | 2,637 / 2,652 |
| Fixed student | 38.625% | 200 | $0.00335108 | 243 / 243 |
| Threshold cascade | 53.550% | 3,426 | $0.02868235 | 1,305 / 1,305 |
| Zero-shot Decider | 84.025% | 0 | $0.08440962 | None |

Request numbering includes all 200 warm-up requests; crossover is evaluated at scored request boundaries, so request 201 is the first scored request. Costs include warm-up and one model load per independent deployment. This weak local teacher validates the complete pipeline and shows the accuracy/cost tradeoff; it is not evidence about a stronger API teacher or a final project result. Fixed-student savings come with a large accuracy loss. Decider is more accurate here but costs more under this explicit scenario. Replay `mean_response_wall_ms` measures local replay execution; it must not be presented as Qwen deployment latency.
