# Extended JIT Project Specification

CS269 | Auditing Confident Predictions in Just in Time AI Compilation

This specification defines the scope, responsibilities, interfaces and evaluation requirements for a two-person JIT compilation project. The system learns a lower-cost classifier from teacher feedback. The extension evaluates how allocating that feedback affects subsequent accuracy and cost.

**Research question:** At the same teacher-query budget, does checking some predictions that the student would normally answer on its own improve accuracy on future requests?

## 1 Scope and objectives

### System definition

An expensive LLM is the **teacher**. A small classifier is the **student**. An AI Function takes text and returns one label from a fixed set, such as the topic of a support request. JIT compilation here means learning a reusable classifier from accumulated teacher answers.

1. **Warm-up:** obtain teacher labels for an initial set of requests.
2. **Compilation:** train a student on those labels using frozen text embeddings and logistic regression.
3. **Routing:** return student predictions for accepted requests and query the teacher for selected requests.
4. **Retraining:** add newly released teacher labels and retrain at fixed checkpoints.

### Audit extension

Confidence-based selection tends to request feedback where the student is uncertain. A confidently wrong answer can therefore go unchecked. For example, the student might repeatedly assign a billing complaint to technical support while reporting high confidence.

An **audit** obtains a teacher label for a request that the ordinary selection policy would have left to the student. The mixed policy reserves part of the existing teacher budget for audits. This allocation may identify errors that improve later learning, while reducing the calls available for uncertain requests. The experiment measures this tradeoff.

### Research outcome requirements

Required outputs are a reproducible JIT system and an evaluation of its cost and learning behavior. Evidence of audit benefit requires improved future student accuracy at a matched query budget, with actual token costs also reported. Negative results remain valid when supported by analysis of wasted queries or insufficient error discovery. Correcting the current audited answer alone does not demonstrate improved learning.

**Core scope:** one classification dataset with independent labels, one fixed teacher, one student architecture, a stationary stream, fixed retraining, and simple random audits. Drift detection, LoRA comparisons, adaptive retraining and a production application are optional extensions after completion of the core study.

## 2 Responsibilities and effort allocation

**Person A** and **Person B** identify the two project roles; names are assigned at M0. Each role receives **24 relative effort units**, representing planning weights rather than hours. Estimates are reviewed after the first working baseline. Each work package corresponds to a GitHub issue and may be divided into smaller tasks.

### Person A responsibilities

| Issue | Deliverable and completion check | Effort |
| --- | --- | --- |
| A1 Data and fixtures | Load the dataset, assign stable IDs, separate splits and evaluation labels, and provide a small fixture plus mock teacher and student components for development without paid calls. | 4 |
| A2 Teacher and usage | Implement the typed AI Function and teacher adapter. Validate labels, record tokens, cost, latency and retries, and support replay through a label-access gate. | 4 |
| A3 Student | Cache frozen embeddings, fit logistic regression, expose predictions and confidence, and save model versions. Train only on teacher labels released so far. | 6 |
| A4 System baselines | Implement always-teacher, exact cache, semantic cache, a fixed embedding classifier, and zero-shot Strands Decider. Supply a threshold routing adapter and component cost records. | 6 |
| A5 Validation and writing | Test owned modules; run and explain system baselines and cost accounting. Write motivation, system design and implementation. Review B's protocol and reproduce one documented run. | 4 |

### Person B responsibilities

| Issue | Deliverable and completion check | Effort |
| --- | --- | --- |
| B1 Experiment runner | Implement predict, select, query, return, then retrain in that order. Integrate A's threshold adapter. Maintain configuration, event logs and seeds. Initial integration uses A's mock components. | 4 |
| B2 Query policies | Implement confidence-only, uniform random, and mixed audit policies. Verify equal budgets, reproducible tie handling, valid audit candidates and no duplicate queries. | 5 |
| B3 Evaluation | Implement accuracy, bypass errors, cost and latency aggregation, calibration and risk-coverage plots. Test known answers on a small hand-written log and enforce label isolation. | 5 |
| B4 Experiments | Run the audit pilot and final matched-seed comparisons. Produce learning and cost plots, analyze audited cases, and maintain the configuration and result manifest. | 6 |
| B5 Validation and writing | Write protocol, results and limitations; assemble the report. Review A's cost and provenance checks and verify setup from a clean checkout. | 4 |

**Workload review:** both roles include implementation, verification and research. A is responsible for baseline adapters and component cost measurement; B is responsible for orchestration and aggregation. Remaining effort is reviewed after the baseline milestone. An imbalance above approximately 20% triggers reassignment of a self-contained issue, such as the decider adapter or a plot, to a named owner.

## 3 Interfaces and data contracts

These interfaces define the project contract and are agreed at M0. A maintains `src/contracts.py`; B reviews changes. The signatures are not existing library APIs.

```text
student.fit(labeled_examples) -> model_version
student.predict(examples) -> Prediction[]
policy.select(predictions, query_budget, audit_count, seed) -> Selection[]
teacher.query(selected_examples) -> TeacherResult[]
```

`Example` contains `id` and `text`. `Prediction` adds `label`, class probabilities, maximum probability as `confidence`, and `model_version`. `Selection` contains `id` and `reason`. `TeacherResult` contains `id`, `teacher_label`, input/output tokens, cost, latency and status. A training record also includes the label source and when it became available.

The selector never receives ground-truth labels or unqueried teacher answers. The runner passes only released teacher labels into `fit`. The scorer joins evaluation labels after predictions are recorded. Model fitting and embedding also return usage records so B can aggregate total cost.

### Repository ownership

| Path | Owner | Purpose |
| --- | --- | --- |
| `src/data/`, `src/teacher/` | A | Inputs, splits, teacher access and usage |
| `src/student/`, `src/baselines/` | A | Embeddings, models and comparison systems |
| `src/policies/`, `src/runner/` | B | Query selection and experiment sequencing |
| `src/evaluation/`, `configs/` | B | Metrics, plots and run settings |
| `tests/runtime/` and `tests/experiments/` | A and B respectively | Independent tests for owned modules |
| `src/contracts.py`, `tests/fixtures/` | A with B review | Shared records and small deterministic examples |
| `docs/`, `report/`, `README.md` | Split by section | A writes system sections; B writes experiment sections and assembles |

**Integration fixtures:** A provides test data, mock components and sample predictions. B provides expected selections and a log with known metrics. These support independent development of the experiment loop and models.

Each event records run and example IDs, batch, seed, model version, prediction before querying, confidence, query reason, released teacher label, returned answer, label availability time, cost and latency. Reasons distinguish `warmup`, `fallback`, `audit`, `random` and `calibration`. Save retraining events separately and link them to model versions.

### M0 configuration decisions

- Assign roles and confirm the deadline, hardware, dataset, closed label set, teacher and frozen embedding model.
- Set an API cap and price every policy, seed and baseline. Each illustrative policy run needs 1,000 teacher labels: 200 warm-up plus 800 stream labels, before calibration and retries. Always-teacher needs 4,200 over the same horizon; replay may reduce physical calls.
- Freeze splits, seeds, batch size, query budget, retraining and calibration in configuration. Check APIs and pin dependencies.

## 4 Experimental protocol

### Standard JIT baseline

The initial baseline is a threshold cascade: accept student predictions at or above a threshold, query the teacher below it, and periodically retrain. This baseline validates the course pipeline and cost accounting before the controlled audit study. The audit study selects requests by batch rankings and is a **batched online experiment**, rather than immediate per-request routing.

### Equal budget policy comparison

Illustrative pilot configuration: 200 warm-up requests, batches of 200, 40 teacher labels per batch, 20 batches, retraining after each batch, and 3 matched seeds. Final settings are fixed before the main runs. All policies share the same warm-up IDs and labels, stream order, model settings and retraining schedule within each seed.

| Policy | Uncertainty queries | Random audits | Total queries |
| --- | --- | --- | --- |
| Confidence only | 40 | 0 | 40 |
| Mixed small audit | 36 | 4 | 40 |
| Mixed larger audit | 30 | 10 | 40 |
| Uniform random | Randomly select 40 from the entire batch | Not designated audits | 40 |

For each policy's current model, let **U** be the 40 least-confident predictions. Confidence-only queries U. Mixed policies take the least-confident 36 or 30 and sample 4 or 10 audits uniformly without replacement from **outside U**. Thus every audit is a case that ordinary confidence-only selection would have accepted. Break confidence ties by stable example ID. Use full batches and reject configurations with too few audit candidates.

Acceptance in this experiment means exclusion from the uncertainty query set; it does not guarantee a high absolute probability. Audit confidence scores and errors must be reported to support claims about confident mistakes.

### Batch execution sequence

1. Predict the whole batch with the current student and save predictions and confidence.
2. Select queries without seeing new teacher labels or evaluation labels.
3. Reveal only the selected teacher answers. Return teacher answers for queried cases and student answers for the rest, including teacher answers for audits.
4. Score those saved predictions and returned answers against independent ground truth.
5. Add the newly released teacher labels and retrain for the next batch.

**Validity rules:** keep development, calibration, warm-up and scored stream partitions separate. Use the development partition to choose settings, then freeze them. Never train on ground truth, future teacher labels or unverified student outputs. If fitting a confidence calibrator, use a separate teacher-labeled calibration set and count its calls. Ground-truth calibration would be a separate supervision setting.

For replay, each run starts with fresh model, cache and label-access state. Precomputed teacher answers remain hidden until queried. Log paid retries and invalid answers; flag runs that do not meet the planned label budget. Report offline annotation spending separately from simulated deployment cost.

## 5 GitHub workflow and milestones

### Repository and review procedure

The project uses one shared repository. The specification is maintained in `docs/PROJECT_PLAN.md` and linked from the README. Markdown is the editable source; the PDF is regenerated after revisions. A decision log and configuration file record the dataset, teacher, model versions, budget and final settings.

1. Create an issue for each A1-A5 and B1-B5 package. Include owner, effort, files, expected output, dependencies and a completion check. Use Todo, In progress, Review and Done to track work.
2. Use short branches such as `a/teacher-adapter` and `b/audit-policy`. Keep each pull request focused on one deliverable.
3. Before review, run the relevant checks and attach a short example output. Explain any changed record fields or configuration keys.
4. The other person reviews shared interfaces, experimental validity and integration. Group routine changes into one review per milestone to reduce interruptions.
5. Merge working changes frequently, update feature branches from `main`, and record blockers in the issue. Keep API keys in local environment variables and large datasets, teacher caches and checkpoints outside Git; commit download instructions, configs and small fixtures.

Avoid simultaneous edits to shared files. B handles dependency-file and README edits after A records required changes in the issue. Interface changes need both people to acknowledge the new contract before dependent code switches to it.

### Milestones and completion criteria

Milestone dates are assigned after the course deadline is confirmed. Approximately the final quarter of available time is reserved for complete experiments, interpretation and writing.

| Milestone | Person A produces | Person B produces | Completion check |
| --- | --- | --- | --- |
| M0 Configuration | Contracts, fixture, model choices | Experiment settings and expected outputs | Independent development is possible with mocks |
| M1 Module development | Teacher and student smoke run | Policies, loop and metrics on fixtures | Owned module checks pass |
| M2 First valid baseline | Real runtime and cost records | Integrated threshold and confidence-only runs | Accuracy and cumulative cost plot reproduce |
| M3 Audit pilot | Course baseline adapters | Mixed and random runs; audit error analysis | No leakage or budget mismatch; freeze main settings |
| M4 Main results | Run system baselines; verify costs | Run matched seeds; aggregate comparisons | Every figure traces to configs and raw logs |
| M5 Submit | System sections and reproduction check | Results sections and report assembly | Both review the complete report and rehearse |

Joint reviews occur at M0, M2 and M3. Routine coordination uses issues and pull requests. Blockers affecting the other role's next deliverable are raised promptly. Both members participate in final interpretation and presentation.

## 6 Evaluation and acceptance criteria

### Comparison groups

**System comparison:** evaluate the JIT cascade against always-teacher, exact-match caching, semantic caching, logistic regression on embeddings, and zero-shot Strands Decider, as listed in the course slides. For a clear fixed-classifier baseline, train once on the shared warm-up teacher labels and do not update it. Fix semantic-cache thresholds on development data. Record framework versions. If a listed baseline is infeasible, agree its treatment with the instructor and document the limitation.

**Audit comparison:** compare confidence-only, uniform random and the two mixed policies with identical teacher-query allowances. Extra audits added on top of unchanged fallback spending cannot establish an equal-budget advantage.

| Result | Measurement |
| --- | --- |
| Returned-answer accuracy | Accuracy of the actual teacher/student answers delivered |
| Future student accuracy by batch | Student accuracy before that batch's labels arrive; shows learning beyond immediate corrections |
| Error on unqueried predictions | Errors divided by requests that bypass the teacher; also report how many bypass |
| Cumulative cost and break-even | Count teacher calls, tokens, embeddings, training, retraining and student inference; compare with always-teacher over the same requests |
| Latency and escalation | Component times, batch completion time and teacher-query fraction; state batching, concurrency and replay assumptions |
| Calibration and risk coverage | Whether confidence tracks correctness and how error changes as the student answers more requests |

Also report teacher agreement separately from ground-truth accuracy, audited teacher disagreement, and per-class errors. Teacher disagreement alone does not establish that the student is wrong. Use paired seed results and show variability; three seeds are an initial target, not strong statistical evidence.

Equal query counts can have different token costs. State pricing dates and compute-cost assumptions. Charge each method for the components it would actually use in an independent deployment, even if physically reused across experiments. Include warm-up, calibration and embeddings where applicable. Count costs from the first warm-up request; report scored-stream accuracy separately. Report when no break-even is reached, pair savings with accuracy, and separate replay timing from measured API latency.

### Acceptance criteria

- A clean checkout can reproduce a small run using documented commands and mock or replay data.
- Configurations, version pins, raw-log locations and figure-generation commands are recorded.
- The report includes cost versus accuracy, learning over time, bypass error, latency, calibration, risk coverage and the required baseline comparisons.
- Both members can explain the comparison controls and interpretation of the audit results. Limited occurrence of confident errors is reported as a limitation. Studies with reduced or imbalanced warm-up data are separately labeled as stress conditions.

Reference basis: CS269 Project Proposals, pages 6-8, and the team's extended JIT background. The contribution is a focused empirical study of feedback allocation within JIT compilation; audit benefits and novelty remain claims to evaluate.
