# Person A → Person B 交接指南

> 本文记录 A 最初交给 B 的接口与数据，保留历史命令。B 已完成的实验、Gemma 探索、复现及待审阅事项请看 [B 侧最新交接](B_HANDOFF_ZH.md)；当前结果口径请以各 `report/` 文件为准。

每批只能向教师询问 40 次时，从中留出少量次数检查学生原本会直接回答的问题，能否提高学生在下一批问题上的准确率？判断依据是新标签到达前的预测，以及每种方法实际消耗的教师 token 和本地计算。

## 1　从交接分支开始

A 的分支 `a/runtime-handoff` 包含 B 已提交的 `b/mock-runner-evaluation`（`ec7a71f`）及其查询策略。A 在本地验证后执行下面的命令发布分支。

```bash
git push -u origin a/runtime-handoff
```

B 在自己的仓库执行下列命令，在独立分支上继续实验。如果已经有新的未合并工作，先保存到自己的分支，再合并交接分支。

```bash
git fetch origin
git switch -c b/full-experiments origin/a/runtime-handoff
```

A 的交接分支可以直接提交 PR 到 `main`，其中已包含上述 B 提交。B 后续的实验提交单独审阅即可。

## 2　B 的首次验收

使用 Python 3.13。以下命令在仓库根目录执行。公开模型权重仅在运行相应的真实模型时需要下载。Strands Decider 的 Python 环境单独安装。

```bash
python -m pip install -r requirements-runtime.txt
python -m unittest discover -v
python -m examples.mock_run
python -m examples.make_fixture
python -m examples.runtime_replay --dataset artifacts/fixture --local-annotations artifacts/fixture/mock_teacher.jsonl --encoder hashing --batch-size 4 --query-budget 2 --audits 1 --policy mixed --out results/fixture-mixed
```

B 原有 mock 应输出学生准确率 0.50、返回答案准确率 0.75 和绕过教师错误 1/2。最后一条命令接入 A 的真实逻辑回归实现，在手写数据上产生 4 次流内查询、3/8 的反馈前学生准确率和 5/8 的返回答案准确率。两项验收都无需 API 密钥。

| 接口或产物 | B 的用法 |
| --- | --- |
| `src/contracts.py` | 输入仅含 `id,text`。选择器接收预测和置信度。B 已有的临时 `Selection` 字段兼容，可在下次维护时统一导入。 |
| `src/data/trec.py` | 生成开发集、校准集、预热和评分流。相同 `--order-seed` 复现相同顺序。 |
| `src.teacher.ReplayTeacher` | 每个方法、每个种子使用一个新实例。各实例可以读同一份已标注的账本，通过 `query(selected)` 获取选中的答案。 |
| `examples/runtime_replay.py` | 单次策略运行入口，写出配置和事件、学生用量、评估结果及模型检查点。 |
| `src.baselines` | A 负责的系统基线。阈值级联系统使用独立入口，允许每批查询数随置信度变化。 |
| `events.json`、`usage.json`、`metrics.json` | 图表用反馈前 `prediction` 衡量学习，用 `returned_answer` 衡量服务准确率。总成本使用 `deployment_total_usd`。 |

## 3　获得教师标注

**B 的正式实验从 DeepSeek 离线回放包开始。** 接收 A 提供的 `deepseek-replay.zip`，保存到 `artifacts/handoff/`。在仓库根目录运行以下命令。解压出的 `ledger.jsonl` 包含模型回答和使用量，`handoff.json` 包含输入及账本的校验信息。B 运行以下步骤无需 API 密钥。

```powershell
Expand-Archive -LiteralPath artifacts/handoff/deepseek-replay.zip -DestinationPath artifacts/teacher/trec6
python -m src.data.trec --output artifacts/trec-full --order-seed 7
python -m src.teacher plan --input artifacts/trec-full/inputs.jsonl --cache artifacts/teacher/trec6
```

看到 `new_unique_annotations` 为 0 即表示正式数据的全部问题均可回放。接着执行第 4 节的策略命令。命令中的每小时 0.10 美元为 CPU 时间的假设费率，报告中应与教师 API 的按 token 计费分别注明。

A 已在独立克隆中从上述压缩包跑通种子 7 的置信度策略。B 的验收值为预热查询 200 次、正式流查询 800 次、反馈前学生准确率 **72.15%**、返回答案准确率 **79.025%**。回放包 SHA-256 为 `45de94cb915f04b244f067bc5ba5a5be08ca752fc13a63b2f174ac3b6c60fb2f`。

需要审阅 A 的原始结果时，将 `deepseek-system-results.zip` 解压到 `results/deepseek/`。其中有六种系统的比较、原始事件、用量和已定价的 Decider 运行。准备好数据与回放包后，从仓库根目录运行 `python results/deepseek/reproduce_comparison.py` 可离线重算该比较。

**开发和复现。** 手写 fixture 完全离线。真实开发试验使用 72 个 TREC 问题和本地 Qwen。A 可以单独分享 `pilot-replay.zip`。B 运行第一条命令生成相同输入，然后将包内的 `qwen.jsonl` 和 `qwen.manifest.json` 解压到 `artifacts/trec-pilot/`，即可直接执行第三条命令。第二条命令供自行生成标签时使用。

```bash
python -m src.data.trec --profile pilot --output artifacts/trec-pilot
python -m examples.local_teacher --inputs artifacts/trec-pilot/inputs.jsonl --out artifacts/trec-pilot/qwen.jsonl
python -m examples.runtime_replay --dataset artifacts/trec-pilot --local-annotations artifacts/trec-pilot/qwen.jsonl --policy mixed --seed 7 --batch-size 12 --query-budget 3 --audits 1 --out results/pilot-mixed
```

**完整离线数据。** 已生成的 `full-replay.zip` 包含全部 4,200 个 ID 的 Qwen 回答和模型清单。B 将两个文件解压至 `artifacts/trec-full/`，运行以下两条命令即可在正式规模验证自己的代码。计算另外两个种子时，数据目录按种子改变，教师文件保持同一个路径。比较不同策略时应始终使用同一教师。

```bash
python -m src.data.trec --output artifacts/trec-full --order-seed 7
python -m examples.runtime_replay --dataset artifacts/trec-full --local-annotations artifacts/trec-full/qwen.jsonl --policy confidence --seed 7 --out results/qwen-s7-confidence
```

此包的 SHA-256 为 `a4d52acaba273904a19861223937019cb389df85c7e71a34505ddcbb5dd75cc3`。上述种子 7 的置信度策略已完成全量验证，预热查询 200 次、流内查询 800 次，反馈前学生准确率 46.95%，返回答案准确率 50.325%。原始 Qwen 标注投入的 API 费用为零。本模型在完整评分流上的教师准确率为 53.45%，解读学生结果时要同时报告这项教师质量。

**正式教师选用 DeepSeek Flash，由 A 统一标注。** 在相同的 48 条开发评分题上，DeepSeek 答对 38 条，Qwen 答对 21 条。7 道地点题中，DeepSeek 答对 5 道，Qwen 答对 0 道。后续审计实验统一使用同一份 DeepSeek 账本。

以下命令供 A 重新采集使用。在仓库根目录的 `.env` 中填写一行 `DEEPSEEK_API_KEY=你的密钥` 即可。Git 已忽略该文件，同名进程环境变量优先。`plan` 在本地检查，`annotate` 会发起付费请求。额度按同一目录中账本的历史累计，第二次调用复用已有条目。以下为建议上限，金额单位为美元。

```bash
python -m src.data.trec --output artifacts/trec-full --order-seed 7
python -m src.teacher plan --input artifacts/trec-pilot/inputs.jsonl --cache artifacts/teacher/trec6
python -m src.teacher annotate --input artifacts/trec-pilot/inputs.jsonl --cache artifacts/teacher/trec6 --allow-paid --max-calls 90 --max-dollars 0.02
python -m src.baselines --warmup artifacts/trec-pilot/warmup.jsonl --stream artifacts/trec-pilot/stream.jsonl --truth artifacts/trec-pilot/scorer/truth.jsonl --teacher-cache artifacts/teacher/trec6 --methods always_teacher --output results/deepseek-teacher-pilot.json
python -m src.teacher plan --input artifacts/trec-full/inputs.jsonl --cache artifacts/teacher/trec6
python -m src.teacher annotate --input artifacts/trec-full/inputs.jsonl --cache artifacts/teacher/trec6 --allow-paid --max-calls 4500 --max-dollars 1
python -m src.teacher summary --cache artifacts/teacher/trec6
```

A 私下交付 `artifacts/teacher/trec6/ledger.jsonl` 及数据清单 `artifacts/trec-full/manifest.json`，B 放到同名路径即可离线回放。账本记录每次请求、模型回复及使用量，无需共享 API key。使用同一组 4,200 个 ID 时，重排三个种子或运行四种策略均可共享这份标注。各策略的模拟成本仍按独立部署会发出的请求分别计算。开发集其余样本和校准集按实际使用量另计。

## 4　各自的下一项交付

**A 负责正式教师和系统基线。** DeepSeek 系统比较沿用 Qwen 对照的学生接受阈值 0.8、语义余弦阈值 0.9 及种子 7，每 200 条请求检查是否重训，以便比较更换教师后的系统行为。CPU 时间按每小时 0.10 美元估值，独立 Decider 的 GPU 时间按每小时 1 美元估值。每个方法的教师用量来自同一份 DeepSeek 标注账本。

```bash
python -m src.baselines --warmup artifacts/trec-full/warmup.jsonl --stream artifacts/trec-full/stream.jsonl --truth artifacts/trec-full/scorer/truth.jsonl --teacher-cache artifacts/teacher/trec6 --threshold 0.8 --semantic-threshold 0.9 --retrain-every 200 --seed 7 --compute-cost-per-hour 0.10 --output results/deepseek/system-full.json
```

**B 负责正式审计实验和报告汇总。** 先固定三个种子（建议 7、19、41）、预算、模型配置和重训节奏。每个种子生成自己的顺序目录，同种子四个方法使用完全相同的输入。每批 200 条，查询 40 条，20 个完整批次。下例中的输出目录分别存放四组结果；其他种子同时替换数据目录、随机数种子和输出目录。

```bash
python -m examples.runtime_replay --dataset artifacts/trec-full --deepseek-cache artifacts/teacher/trec6 --seed 7 --policy confidence --compute-usd-per-hour 0.10 --out results/s7-confidence
python -m examples.runtime_replay --dataset artifacts/trec-full --deepseek-cache artifacts/teacher/trec6 --seed 7 --policy mixed --audits 4 --compute-usd-per-hour 0.10 --out results/s7-mixed4
python -m examples.runtime_replay --dataset artifacts/trec-full --deepseek-cache artifacts/teacher/trec6 --seed 7 --policy mixed --audits 10 --compute-usd-per-hour 0.10 --out results/s7-mixed10
python -m examples.runtime_replay --dataset artifacts/trec-full --deepseek-cache artifacts/teacher/trec6 --seed 7 --policy random --compute-usd-per-hour 0.10 --out results/s7-random
python -m src.data.trec --output artifacts/trec-s19 --order-seed 19
```

每次运行应有 200 次预热查询、800 次流内查询和 20 个评分批次。检查四个方法第一批的反馈前预测是否相同；后续批次才反映查询选择的影响。汇总配对种子的准确率、绕过教师的错误、审计样本的置信度和错误、查询量以及成本曲线。两人共同审阅结果及限制。

协议审阅确认了按批次预测、选择、释放标签、重训的顺序，以及评估真值的隔离。B 扩展第三方组件时，建议在查询教师前校验整批学生概率，并独立校验用量为有限数值及 token 为整数。当前 A 的接口已验证自身输出。B 的 runner 在最后一批结束后保存一次新训练的模型；A 的阈值基线在实验终点跳过这次训练。对比两者训练费时，应注明保存最终模型的这项差异。

开发实验的实测表、教师质量和成本口径见[系统报告](../report/SYSTEM_ZH.md)。各组件的接口细节见[教师](teacher.md)、[学生](student.md)和[系统基线](baselines.md)。
