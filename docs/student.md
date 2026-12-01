# Frozen embedding student

## Components

`src.student.FrozenLogisticStudent` trains scikit-learn logistic regression on frozen text features. It implements B's `StudentLike` contract:

```python
student.fit([(example, released_teacher_label), ...])  # returns model_version
student.predict(examples)  # list of src.contracts.Prediction
```

Each prediction includes the example ID, predicted label, maximum class probability, probability mapping and model version. A configured closed label set is included in every probability mapping; labels absent from training receive probability zero. Confidence is an uncalibrated model probability. It is not a guarantee of correctness.

The default head uses `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, tol=1e-5, random_state=seed)`. Training data is sorted by stable ID before fitting. The classifier is refit on all labels released so far, rather than incrementally updating on only the newest batch.

If warm-up contains only one observed label, the student uses an explicitly recorded `constant-one-class` head. It returns probability one for that label until a second class becomes available. Formal experiments should check warm-up class coverage; this edge-case fallback must not be interpreted as calibrated certainty.

## Frozen MiniLM encoder

`MiniLMEncoder` uses `sentence-transformers/all-MiniLM-L6-v2` at immutable revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its behavior follows the [official model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md): attention-mask-aware mean pooling, L2 normalization, 384 features, and a maximum of 256 word pieces per input. The encoder runs in evaluation/inference mode with gradients disabled. Only the logistic head is trained.

The implementation uses Transformers directly, so `sentence-transformers` is not required. Model loading is lazy. `local_files_only=True` prohibits network access and requires the pinned snapshot in the Hugging Face cache. With the default `False`, loading may download public model/tokenizer files. Remote Python code is disabled and model weights are loaded from safetensors.

```python
from src.student import CachedEncoder, MiniLMEncoder, FrozenLogisticStudent

encoder = CachedEncoder(
    MiniLMEncoder(local_files_only=True, device="cpu", compute_cost_per_hour=0.25),
    cache_dir="artifacts/embeddings",
)
student = FrozenLogisticStudent(
    encoder,
    labels=("World", "Sports", "Business", "Sci/Tech"),
    seed=7,
    compute_cost_per_hour=0.25,
)
```

Label spelling is supplied by the selected dataset configuration; the labels above are illustrative. The hourly rate is also an example, not a measured price.

`HashingEncoder(dimension=384)` provides deterministic word/bigram hashing without downloads. It is an **offline testing backend**, not a semantic model or a substitute for MiniLM in research results. Reports must identify which encoder was used.

## Encoder interface and cache

Every encoder exposes `encode(texts) -> numpy.ndarray` with shape `(n, dimension)`, `dimension`, `fingerprint` and an append-only `usage_records` list. Empty input returns shape `(0, dimension)` without performing work. Non-string inputs and invalid output shapes or nonfinite features are rejected.

`CachedEncoder(encoder, cache_dir)` stores JSON vectors under content-addressed paths. The key hashes the encoder fingerprint and exact UTF-8 text. The fingerprint includes the model revision, pooling, normalization, sequence limit, precision/backend and device, or the hashing algorithm version and dimension. Identical text with a different example ID reuses the embedding; changing text or encoder identity creates another entry.

Cache writes use atomic replacement. Entries validate the encoder identity, text hash, dimension, finite vector values and timing metadata before reuse. A sidecar cost profile records measured cold-cache I/O and encoder setup. Entries from the earlier schema without these measurements, or entries whose profile write was interrupted, are recomputed. Other malformed entries raise an error rather than silently returning incorrect features. The cache stores text hashes and vectors, not source text or labels. Dependency versions should remain pinned across experiments.

## Label access and provenance

The runner and teacher access gate are responsible for releasing only labels that the policy queried. A plain `(example, label)` tuple cannot prove the label's origin. The student therefore does not claim to authenticate teacher access independently of the runner.

The student accepts only explicit labeled pairs, never reads labels from `Example`, and never trains automatically on its own predictions. It validates unique nonempty string IDs, text types, nonempty labels and membership in the configured label set. Repeated fitting must retain all previously released IDs, labels and input text. Changed or removed records are rejected. `training_provenance` records IDs, exact-text SHA-256 hashes and supplied teacher labels. The runner supplies release batch/time information in its own training log.

## Versions and checkpoints

The `lr-...` model version derives from the encoder identity, training configuration, released records and fitted parameters. Reordering identical training input does not change the version. New labels or changed parameters produce a different version. Repeated identical fits may retain the same content-derived version.

```python
student.save("artifacts/student.json")
restored = FrozenLogisticStudent.load("artifacts/student.json", encoder=encoder)
```

Checkpoints contain JSON coefficients, class order, training provenance, model configuration and usage history. They do not use pickle. Loading checks integrity and compatibility with the supplied encoder. A cached encoder's already-charged text keys are also restored so resuming a run does not charge surviving cached vectors twice. Encoder weights remain in the model cache; they are not duplicated in the checkpoint. Checkpoints contain teacher labels and should be treated as experiment artifacts rather than unrestricted fixtures.

## Usage and cost accounting

`student.usage_records` is append-only. Each fit or predict call copies the new encoding records, then appends an **exclusive** `student_train` or `student_predict` record that excludes embedding time. Consumers can snapshot the list length and aggregate only newly appended records. Do not add the encoder's ledger again when aggregating the student's records.

| Field | Meaning |
| --- | --- |
| `operation` | `embedding`, `student_train` or `student_predict` |
| `items` | Number of input items for the operation |
| `wall_ms` | Measured operation elapsed time; cache records include lookup and storage |
| `compute_ms` | Physically executed encoder or classifier work, excluding model setup |
| `overhead_ms` | Cache lookup/storage overhead, charged separately from encoder compute |
| `setup_ms` | Physically measured model/tokenizer initialization |
| `deployment_compute_ms` | Compute attributed to an independent deployment, including reused embeddings |
| `deployment_overhead_ms` | Original cold-cache I/O allocation on first text use; current hit I/O on subsequent uses |
| `deployment_setup_ms` | Full recorded encoder initialization, charged once per independent deployment |
| `computed_items`, `cache_hits` | Number of new vectors and reused requests, including same-call duplicates |
| `cost` | `(compute_ms + overhead_ms + setup_ms) / 3,600,000 * compute_cost_per_hour` |
| `deployment_cost` | `(deployment_compute_ms + deployment_overhead_ms + deployment_setup_ms) / 3,600,000 * compute_cost_per_hour` |

For a cache miss, measured encoding time excluding setup is allocated equally among its unique texts. Cold lookup and vector materialization overhead are also recorded as per-text batch allocations. First use of a cached text in a **fresh `CachedEncoder` instance** charges these original allocations to the new deployment, even if no model computation occurs physically. Full recorded model/tokenizer setup is charged once, including when that deployment uses only a subset of the original batch. Repeated texts within the same wrapper incur current lookup overhead rather than another original encoding/materialization charge. A genuinely missing or deleted vector incurs recomputation. Each independent experiment must create a fresh wrapper; the disk cache may be shared.

These are timing-based estimates. Cached per-text allocations are batch means, not individual request latency or a new measurement of the replayed deployment. The cost-profile file write itself is measured physical instrumentation overhead but excluded from the simulated cold-I/O allocation. Physical and simulated deployment costs must be reported separately. The default hourly rate is zero, meaning compute is **unpriced**, not that it is free. Both embedding and classifier rates must be configured for monetized totals. Teacher usage remains separate.

`student_factory(encoder_factory, labels=..., **student_kwargs)` returns the zero-argument factory expected by the runner. Both the student and encoder wrapper are fresh for each invocation.

## Dependencies and verification

Validated environment: Python 3.13.7, `numpy==2.2.6`, `scikit-learn==1.8.0`, `torch==2.9.0` (local build `2.9.0+cu130`, CPU execution), `transformers==4.57.3`, `tokenizers==0.22.1`, `safetensors==0.7.0`, and `huggingface-hub==0.36.0`.

Offline tests:

```text
python -m unittest discover -s tests/runtime -p "test_student*.py" -v
```

The real MiniLM test is opt-in and uses only cached files. In PowerShell:

```powershell
$env:JIT_TEST_MINILM = "1"
python -m unittest discover -s tests/runtime -p "test_student*.py" -v
```

Checks cover binary/multiclass probability parity with scikit-learn, one-class warm-up, cumulative labels, invalid input, checkpoint round trips, cache reuse, accounting, and the real frozen encoder plus logistic head. The tiny real-model smoke test validates execution, not course-project accuracy.
