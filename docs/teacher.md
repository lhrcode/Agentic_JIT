# Teacher annotation and replay

The optional real Strands `@ai_function` teacher uses a separate prompt and
append-only ledger while implementing the same `teacher.query(...)` interface.
See the [AI Function integration guide](AI_FUNCTION_ZH.md). Its outputs are
never presented as results from the frozen replay campaign below.

The teacher classifies each question into one closed-set label. The default is TREC-6: `ABBR`, `DESC`, `ENTY`, `HUM`, `LOC`, `NUM`. The frozen prompt defines each category, including descriptions and numeric dates/times. Every request asks for exactly one label, uses `deepseek-flash`, disables thinking, caps output at 32 tokens, and sends no tools, search, files, prior conversation or student prediction. Responses outside the label set are rejected.

## Service settings and prices

Verified on November 30, 2026: DeepSeek documents `deepseek-flash` as the alias for DeepSeek-V4.1-Flash-1017. Its per-million-token USD rates are:

| Usage | Off-peak | Peak |
| --- | ---: | ---: |
| Input cache hit | 0.003 | 0.006 |
| Input cache miss | 0.15 | 0.30 |
| Output | 0.60 | 1.20 |

DeepSeek applies the tariff automatically. There is no off-peak request flag. Published peak windows are weekdays 01:00-04:00 and 06:00-10:00 UTC, excluding Chinese public holidays; other times are off-peak. The code estimates the tier from local completion time in UTC. It does not implement the holiday calendar or verify invoice timestamps, so costs are estimates. The dollar guard always uses peak rates. Check pricing before a new annotation campaign; the alias can change, and `annotation_version` should change when intentionally reannotating with a new model/prompt snapshot.

Sources: [Models and pricing](https://api-docs.deepseek.com/quick_start/pricing/), [Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/), [Thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/).

## Prepare and price the input

Use a saved UTF-8 JSONL file with **only** string IDs and text. Do not include ground truth, student predictions or confidence values.

```json
{"id":"trec-train-12","text":"What is the capital of France?"}
{"id":"trec-train-19","text":"How many days are in a leap year?"}
```

From the repository root, this command reads local files and makes no API calls:

```bash
python -m src.teacher plan --input data/trec/annotation_inputs.jsonl --cache artifacts/teacher/trec6
```

It reports missing unique annotations, serialized input size, and a conservative one-attempt reservation. Include retries and existing ledger spending when setting caps. For paid annotation, set `DEEPSEEK_API_KEY` in the process environment or add `DEEPSEEK_API_KEY=your-key` to the repository-root `.env` file. The process environment takes precedence. Git ignores the local file. Replay runs without a key.

## Optional local tokenizer estimate

Save the [official tokenizer ZIP](https://cdn.deepseek.com/api-docs/deepseek_v4_tokenizer.zip), linked by [DeepSeek's token guidance](https://api-docs.deepseek.com/quick_start/token_usage/), as `artifacts/tokenizers/deepseek_v4_tokenizer.zip`. In an environment containing the optional `tokenizers==0.22.1` package, run:

```bash
python -m examples.estimate_deepseek --tokenizer-zip artifacts/tokenizers/deepseek_v4_tokenizer.zip --input artifacts/trec-pilot/inputs.jsonl
python -m examples.estimate_deepseek --tokenizer-zip artifacts/tokenizers/deepseek_v4_tokenizer.zip --input artifacts/trec-full/inputs.jsonl
```

The estimator reads only local files; it never downloads anything or calls an API. Core teacher/replay functionality does not require the optional tokenizer package. The output records the archive tokenizer hash, prompt fingerprint, duplicate count, token counts and no-cache-discount prices. It estimates one successful request per unique text, with either 3 or 32 output tokens. Use `--extra-input-tokens 8` to explore an extra wrapper allowance; this is an assumption, not a guaranteed error bound.

The following estimates use the saved order-seed 7 inputs, the frozen prompt and the November 30 public prices.

| Input set | Input rows | Unique texts | Total input tokens after deduplication | 3 output tokens off-peak | 3 output tokens peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development pilot | 72 | 72 | 9,740 | $0.001591 | $0.003181 |
| Full stream plus warm-up | 4,200 | 4,147 | 561,684 | $0.091717 | $0.183434 |

The system prompt is 121 tokens. Including the archive's BOS/User/Assistant markers, mean input size is about 135 tokens per call. Labels plus EOS take 2-3 tokens. If every full-campaign response instead uses the entire 32-token output allowance, the estimate is $0.163875 off-peak or $0.327750 peak. These figures exclude retries and other experiments; cache hits may lower input charges. The public chat template may differ from the live non-thinking endpoint, so reported service usage remains authoritative. These are estimates, not measured project results or invoices.

The `src.teacher plan` byte-based reservations are intentionally much larger than tokenizer estimates. They reserve worst-case input bytes plus overhead before each call, then replace that reservation with recorded peak-priced usage. The sum of planned reservations is not the expected bill.

## Explicit paid annotation

The following is a command template, not a record of an experiment. Choose limits after reviewing the plan and available budget:

```bash
python -m src.teacher annotate --input data/trec/annotation_inputs.jsonl --cache artifacts/teacher/trec6 --allow-paid --max-calls 100 --max-dollars 0.10
python -m src.teacher summary --cache artifacts/teacher/trec6
```

Both caps apply to the **entire existing cache ledger**, not just the latest process. Default limits additionally reject requests above 24,000 serialized UTF-8 bytes, permit at most two attempts per uncached example, and cap each response at 32 output tokens. A request reserves peak-priced input bytes plus 1,024 overhead tokens and the maximum output; this is a conservative estimate, not an exact tokenizer bound. Observed usage exceeding the reservation stops the operation. A low cap can stop a long input file partway through; completed records remain reusable.

Re-running the same command reuses completed annotations without paid calls. The cache key hashes the exact text, frozen prompt, model, output options and annotation version. It deliberately excludes example ID and seed: the same question remains reusable across seed orderings and renamed IDs. Changed content or settings require a fresh annotation. Only valid responses become reusable labels.

For another label set, add `--labels negative positive` and a neutral `--task-description`. Supply identical options to `plan`, `annotate` and `replay`.

For the full TREC run, A applied one shared call and dollar budget across 24 concurrent requests. The same command resumes that collection; successful responses in the pilot, warm-up and partial shards count toward the lifetime limits. The runner publishes the canonical replay ledger after verifying complete coverage. While a parallel campaign has unpublished records, use the same parallel entry point to resume it.

```bash
python -m examples.annotate_parallel --input artifacts/trec-full/inputs.jsonl --cache artifacts/teacher/trec6 --workers 24 --allow-paid --max-calls 4500 --max-dollars 1 --max-input-bytes 1200
```

## Replay without revealing future labels

```python
from src.teacher import ReplayTeacher

teacher = ReplayTeacher("artifacts/teacher/trec6")
assert not teacher.released_ids
results = teacher.query(selected_examples)
```

`selected_examples` contains only examples selected by that policy. A fresh instance has a fresh access set. Missing annotations raise an error and never trigger a paid request; a partly missing batch releases nothing. Reusing an already released ID with changed text is rejected. Keep the object behind the teacher interface: do not pass the ledger or teacher internals to query policies or student training.

For a command-line replay, provide a JSONL file containing **only the selected requests**, not the complete experiment stream:

```bash
python -m src.teacher replay --input selected_requests.jsonl --cache artifacts/teacher/trec6 --output results/selected_teacher_answers.jsonl
```

`TeacherResult` preserves the shared fields `id`, `teacher_label`, `input_tokens`, `output_tokens`, `cost`, `latency_ms`, `status`. Its tokens, estimated cost and service latency include all known paid attempts needed to obtain that annotation, including rejected answers. Reusing annotations returns those recorded deployment estimates; it does not claim a future teacher call is free. Replay latency is historical service latency, not measured network latency for the simulated run. A separate `usage_records` list exposes cache-hit/miss counts, request IDs and model provenance for queried labels. Repeated query calls are charged repeatedly in the simulated result; the experiment runner should avoid duplicate queries.

Before comparing policies, B should save `teacher.campaign_manifest` in the run manifest. It exposes no labels and lists returned model names, explicit dated revisions, backend fingerprints and request-configuration hashes. Alias-only responses cannot establish an immutable model version. Changes in `system_fingerprint` alone do not prove model drift. Alias versus version-name spelling is also not treated as a conflict.

If two clearly dated Flash revision names occur under the same frozen request configuration, annotation stops after preserving that response and its cost, and replay refuses the mixed campaign. Begin a separately reviewed campaign with a new `annotation_version` when intentionally switching models; do not silently combine the old and new labels. The guard cannot detect an unannounced backend change when responses report only the unchanged alias. Freeze the completed cache for final comparisons and disclose that version limit.

## Spending ledger and failures

`ledger.jsonl` stores a flushed start event before each request and a finish event afterward. Finish records retain usage, context-cache hit/miss tokens, model and response identifiers, raw answer, outcome, elapsed time, estimated cost and peak-priced budget charge. Successful finish records contain the reusable annotation, so a crash cannot leave a completed annotation only in memory. Known rejected responses consume budget and remain counted when a later retry succeeds. `summary` reports physical annotation attempts separately from deployment replay.

A timeout, HTTP failure, malformed response or missing usage may have an unknown bill. Such failures are recorded and **not automatically retried**. Unfinished start events also block new paid calls. Reconcile them with the provider's usage records before any further annotation; there is intentionally no command that silently clears unknown charges. Preserve the original ledger. A leftover `writer.lock` similarly requires checking that no writer is running before removing that lock. Only one writer may use a cache at a time.

Runtime tests use fake transports and temporary caches. The completed live campaign covers the 72 pilot requests and all 4,200 full-stream IDs. Physical usage, replay costs and comparative accuracy are recorded in the [machine-readable system results](../report/full_system_summary.json). Costs use the service's returned token counts and published tariffs. Provider invoice reconciliation is separate.
